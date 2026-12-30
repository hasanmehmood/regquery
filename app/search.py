"""Hybrid retrieval: BM25 and vector search, fused with reciprocal rank fusion,
then reranked by a cross-encoder that reads the question and passage together."""
import time
from functools import lru_cache

from elasticsearch import Elasticsearch

from . import config

es = Elasticsearch(config.ES_URL, request_timeout=30)

FIELDS = ["title_no", "title_name", "part", "part_name", "section", "heading",
          "text", "url", "chunk"]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(config.RERANK_MODEL)


_vectors = {"at": 0.0, "value": False}


def has_vectors():
    # Checked at most once a minute; the answer only changes during a load.
    if time.time() - _vectors["at"] > 60:
        r = es.count(index=config.INDEX, query={"exists": {"field": "vector"}})
        _vectors.update(at=time.time(), value=r["count"] > 0)
    return _vectors["value"]


def keyword(query, flt, size):
    q = {
        "bool": {
            "must": {
                "multi_match": {
                    "query": query,
                    "fields": ["heading^3", "part_name^1.5", "text"],
                    "type": "most_fields",
                }
            },
            "filter": flt,
        }
    }
    return es.search(index=config.INDEX, query=q, size=size, source=FIELDS)["hits"]["hits"]


def semantic(query, flt, size):
    vector = next(iter(embedder().embed([QUERY_PREFIX + query]))).tolist()
    knn = {"field": "vector", "query_vector": vector, "k": size,
           "num_candidates": size * 5, "filter": flt}
    return es.search(index=config.INDEX, knn=knn, size=size, source=FIELDS)["hits"]["hits"]


def search(query, titles=None, k=config.TOP_K):
    flt = [{"terms": {"title_no": titles}}] if titles else []
    runs = {"keyword": keyword(query, flt, config.CANDIDATES)}
    if has_vectors():
        runs["semantic"] = semantic(query, flt, config.CANDIDATES)

    scores, found, via = {}, {}, {}
    for name, hits in runs.items():
        for rank, h in enumerate(hits):
            scores[h["_id"]] = scores.get(h["_id"], 0) + 1 / (60 + rank)
            found[h["_id"]] = h["_source"]
            via.setdefault(h["_id"], []).append(name)

    # Fusion gives a cheap shortlist; the cross-encoder then scores each
    # shortlisted passage against the question, which is slower but sharper.
    shortlist = sorted(scores, key=scores.get, reverse=True)[:config.RERANK_POOL]
    if shortlist:
        texts = [f"{found[i]['heading']}\n{found[i]['text']}" for i in shortlist]
        rr = list(reranker().rerank(query, texts))
        shortlist = [i for _, i in sorted(zip(rr, shortlist), key=lambda p: -p[0])]

    # Search works on passages, but rules are read by section: a condition and
    # its exceptions often sit in neighbouring passages. So the best-ranked
    # sections are handed over whole, and the rest as their best passage.
    out, seen = [], set()
    for _id in shortlist:
        doc = found[_id]
        key = (doc["title_no"], doc["section"])
        if key in seen:
            continue
        seen.add(key)
        if len(out) < config.FULL_SECTIONS:
            text, complete = whole_section(doc)
            doc = {**doc, "text": text, "whole": complete}
        out.append({**doc, "id": _id, "matched_by": via[_id]})
        if len(out) == k:
            break
    return out


def whole_section(doc):
    """Join the passages of a section, in order, around the one that matched.

    Returns the text and whether it is the complete section: a very long
    section is limited to a window of passages around the match."""
    lo = max(0, doc["chunk"] - config.SECTION_WINDOW)
    hits = es.search(
        index=config.INDEX, size=2 * config.SECTION_WINDOW + 1, source=["text", "chunk"],
        sort=["chunk"],
        query={"bool": {"filter": [
            {"term": {"title_no": doc["title_no"]}},
            {"term": {"section": doc["section"]}},
            {"range": {"chunk": {"gte": lo, "lte": doc["chunk"] + config.SECTION_WINDOW}}},
        ]}},
    )["hits"]["hits"]
    hi = doc["chunk"] + config.SECTION_WINDOW
    last = hits[-1]["_source"]["chunk"] if hits else doc["chunk"]
    complete = lo == 0 and last < hi   # started at the top and ran out before the window did
    return "\n".join(h["_source"]["text"] for h in hits), complete


_stats = {"at": 0.0, "value": None}


def stats():
    """Corpus figures for the page header, recomputed at most every 20 seconds."""
    if _stats["value"] is None or time.time() - _stats["at"] > 20:
        _stats.update(at=time.time(), value=_compute_stats())
    return _stats["value"]


def _compute_stats():
    if not es.indices.exists(index=config.INDEX):
        return {"passages": 0, "sections": 0, "titles": [], "hybrid": False}
    r = es.search(
        index=config.INDEX, size=0, track_total_hits=True,
        aggs={
            "titles": {
                "terms": {"field": "title_no", "size": 60, "order": {"_key": "asc"}},
                "aggs": {"name": {"terms": {"field": "title_name", "size": 1}}},
            },
            "sections": {"filter": {"term": {"chunk": 0}}},
        },
    )
    titles = [
        {"number": b["key"], "passages": b["doc_count"],
         "name": b["name"]["buckets"][0]["key"] if b["name"]["buckets"] else ""}
        for b in r["aggregations"]["titles"]["buckets"]
    ]
    return {"passages": r["hits"]["total"]["value"],
            "sections": r["aggregations"]["sections"]["doc_count"],
            "titles": titles, "hybrid": has_vectors()}
