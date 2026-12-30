"""Load the Code of Federal Regulations into Elasticsearch.

    python -m app.ingest --titles 16,21      # chosen titles
    python -m app.ingest --all               # every title (slow: hours with vectors)
    python -m app.ingest --all --no-vectors  # keyword index only, much faster

Each title is streamed from the public eCFR API as one XML file, split into
sections, chunked, embedded and bulk indexed. Re-running a title replaces it.
"""
import argparse
import logging
import tempfile
import time

import httpx
from elasticsearch import Elasticsearch, helpers
from lxml import etree
from urllib.parse import quote

from . import config

MAPPING = {
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {
        "properties": {
            "title_no": {"type": "integer"},
            "title_name": {"type": "keyword"},
            "part": {"type": "keyword"},
            "part_name": {"type": "text"},
            "section": {"type": "keyword"},
            "heading": {"type": "text"},
            "text": {"type": "text"},
            "url": {"type": "keyword", "index": False},
            "chunk": {"type": "integer"},
            "vector": {
                "type": "dense_vector",
                "dims": config.EMBED_DIMS,
                "index": True,
                "similarity": "cosine",
            },
        }
    },
}

log = logging.getLogger("regquery")
LEVELS = {"DIV1": "title", "DIV3": "chapter", "DIV5": "part"}


def clean(s):
    return " ".join((s or "").split())


def download(client, number, date, dest):
    url = f"{config.ECFR_API}/full/{date}/title-{number}.xml"
    with client.stream("GET", url) as r:
        r.raise_for_status()
        for block in r.iter_bytes(1 << 20):
            dest.write(block)
    dest.flush()


def sections(path, number):
    """Yield one dict per section, carrying the names of its title and part."""
    names = {}
    stack = []
    seen = set()
    for event, el in etree.iterparse(path, events=("start", "end")):
        tag = el.tag
        if event == "start":
            if tag.startswith("DIV"):
                stack.append(el)
            continue
        if tag == "HEAD" and stack and el.getparent() is stack[-1]:
            level = LEVELS.get(stack[-1].tag)
            if level:
                names[level] = clean("".join(el.itertext()))
                if level == "part":
                    names["part_no"] = stack[-1].get("N", "")
        if not tag.startswith("DIV"):
            continue
        stack.pop()
        if tag == "DIV8":
            paras = []
            heading = ""
            for cell in el.iter("TD", "TH"):   # keep table cells apart
                cell.tail = (cell.tail or "") + " "
            for child in el:
                if not isinstance(child.tag, str):   # comment or processing instruction
                    continue
                body = clean("".join(child.itertext()))
                if child.tag == "HEAD":
                    heading = body
                elif body:
                    paras.append(body)
            sec = clean(el.get("N", "")).replace("§", "").strip()
            if sec in seen:
                # The passage ids are built from the section number, so a
                # repeated number would overwrite the first one.
                log.warning("title %s: section %s appears twice, kept the first", number, sec)
            elif paras and sec:
                seen.add(sec)
                yield {
                    "title_no": number,
                    "title_name": names.get("title", f"Title {number}"),
                    "part": names.get("part_no", ""),
                    "part_name": names.get("part", ""),
                    "section": sec,
                    "heading": heading,
                    "paras": paras,
                    "url": f"https://www.ecfr.gov/current/title-{number}/section-{quote(sec)}",
                }
        if tag in ("DIV8", "DIV9"):
            el.clear()
            parent = el.getparent()
            if parent is not None:
                while el.getprevious() is not None:
                    del parent[0]


def chunks(paras, limit=config.CHUNK_CHARS):
    buf, size = [], 0
    for p in paras:
        while len(p) > limit:  # a single very long paragraph
            cut = p.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if buf:
                yield "\n".join(buf)
                buf, size = [], 0
            yield p[:cut]
            p = p[cut:].strip()
        if size + len(p) > limit and buf:
            yield "\n".join(buf)
            buf, size = [], 0
        buf.append(p)
        size += len(p)
    if buf:
        yield "\n".join(buf)


def docs(path, number):
    for s in sections(path, number):
        paras = s.pop("paras")
        for i, text in enumerate(chunks(paras)):
            yield {**s, "chunk": i, "text": text}


def batched(it, n):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def actions(es, path, number, embedder, resume):
    for batch in batched(docs(path, number), 64):
        for d in batch:
            d["_id"] = f"{d['title_no']}-{d['section']}-{d['chunk']}"
        if resume:  # skip passages a previous, interrupted run already indexed
            got = es.mget(index=config.INDEX, ids=[d["_id"] for d in batch], source=False)
            have = {x["_id"] for x in got["docs"] if x.get("found")}
            batch = [d for d in batch if d["_id"] not in have]
            if not batch:
                continue
        if embedder:
            texts = [f"{d['heading']}\n{d['text']}" for d in batch]
            for d, v in zip(batch, embedder.embed(texts, batch_size=16)):
                d["vector"] = v.tolist()
        for d in batch:
            yield {
                "_index": config.INDEX,
                "_id": d.pop("_id"),
                "_source": d,
            }


def run(titles=None, all_titles=False, vectors=True, resume=False, embedder=None):
    es = Elasticsearch(config.ES_URL, request_timeout=120)
    if not es.indices.exists(index=config.INDEX):
        es.indices.create(index=config.INDEX, **MAPPING)

    if vectors and embedder is None:
        from fastembed import TextEmbedding
        embedder = TextEmbedding(config.EMBED_MODEL)
    if not vectors:
        embedder = None

    client = httpx.Client(timeout=600, follow_redirects=True)
    r = client.get(f"{config.ECFR_API}/titles.json")
    r.raise_for_status()
    listing = r.json()["titles"]
    meta = {t["number"]: t for t in listing if not t.get("reserved")}
    wanted = sorted(meta) if all_titles else (titles or config.DEFAULT_TITLES)

    for number in wanted:
        if number not in meta:
            print(f"title {number}: not available, skipped", flush=True)
            continue
        started = time.time()
        with tempfile.NamedTemporaryFile(suffix=".xml") as tmp:
            download(client, number, meta[number]["up_to_date_as_of"], tmp)
            if not resume:
                es.delete_by_query(
                    index=config.INDEX,
                    query={"term": {"title_no": number}},
                    refresh=True,
                    conflicts="proceed",
                )
            count = 0
            for ok, _ in helpers.streaming_bulk(
                es, actions(es, tmp.name, number, embedder, resume), chunk_size=200
            ):
                count += ok
        print(
            f"title {number} ({meta[number]['name']}): "
            f"{count} passages added in {time.time() - started:.0f}s",
            flush=True,
        )

    es.indices.refresh(index=config.INDEX)
    print("total passages:", es.count(index=config.INDEX)["count"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", default=",".join(map(str, config.DEFAULT_TITLES)))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-vectors", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="keep what is indexed and add only missing passages; "
                         "existing passages are not updated or given vectors")
    args = ap.parse_args()
    run(
        titles=[int(x) for x in args.titles.split(",") if x.strip()],
        all_titles=args.all,
        vectors=not args.no_vectors,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
