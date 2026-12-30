# RegQuery

Ask the US Code of Federal Regulations a question in plain English and get a
short answer whose claims are cited to the exact section, and the exact
passage, they came from.

![RegQuery answering two questions, with citations opening the quoted passage](screenshots/demo.gif)

The recording shows a question, the streamed answer, and citations opening the
quoted passage in its source section, followed by a follow-up question. To try
it yourself, [run it locally](#run-it-locally) with one command.

![RegQuery answering a question with citations](screenshots/answer-with-citations.png)

This is a demo project built on public data. The regulation text comes from the
public [eCFR API](https://www.ecfr.gov/developers/documentation/api/v1); US
federal regulations are in the public domain. It is not legal advice.

## What it shows

- **Hybrid retrieval over a large legal corpus.** Keyword search (BM25) finds
  exact terms and section numbers; vector search finds passages that use
  different words for the same idea. Both run in one Elasticsearch index.
- **A three-stage ranking pipeline.** The two result lists are merged with
  reciprocal rank fusion, then a cross-encoder rereads the top 40 against the
  question.
- **Search by passage, read by section.** Long rules are indexed in passages,
  but a condition and its exceptions often sit in neighbouring passages, so the
  top three sections are expanded to their full text (up to 15 passages each)
  before they go to the model.
- **Citations that can be checked.** Each section is passed to the model as a
  document with citations enabled, so every cited span is an exact quote from
  text that was really retrieved. The page highlights the quote in the source.
- **It says when it doesn't know.** The model answers only from the retrieved
  sections and names what is missing otherwise.
- **Built to be left running in public.** Per-visitor rate limits, a daily cap
  on paid answers that is stored in Elasticsearch so it survives restarts, a
  cap on concurrent searches, request-size limits, and a search-only mode when
  there is no API key or the budget is used up.

## How it works

```
eCFR API (one XML file per title)
   │
   ▼  app/ingest.py     stream-parse XML → sections → passages → embeddings
Elasticsearch           one index: text (BM25) + 384-dim vectors (kNN)
   │
   ▼  app/search.py     BM25 + kNN → rank fusion → cross-encoder rerank
   │                    → top sections expanded to full text
   ▼  app/main.py       FastAPI: sections sent to the model as citable
   │                    documents; answer streamed back over SSE
   ▼  app/static/       single-page UI: answer, citation chips, source panel
```

| Piece | Choice |
|---|---|
| API | Python 3.12, FastAPI, server-sent events |
| Search | Elasticsearch 8: BM25 and dense-vector kNN |
| Embeddings | `bge-small-en-v1.5` via fastembed, runs locally on CPU |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder, runs locally on CPU |
| Answers | Claude API with streaming and document citations |
| Front end | One HTML file, no framework, no build step (fonts from Google Fonts) |
| Packaging | Docker Compose; also deployable as two services on Railway |

Only the written answer calls a paid API. Ingest, embedding, search and
reranking all run on your own machine.

## Run it locally

Requires Docker with Compose 2.24 or later. One command:

```bash
git clone https://github.com/hasanmehmood/regquery.git && cd regquery
docker compose up --build
```

Then open http://localhost:8080.

That starts Elasticsearch and the app, and on first start the app loads a
sample of the regulations by itself: CFR Title 16, Commercial Practices (about
4,000 passages: telemarketing, warranties, labelling, consumer rules). You can
search within a minute; the page shows the passage count growing until the load
finishes, which takes around 15 minutes on a laptop. The data is kept in a
Docker volume, so later starts are immediate.

**No API key is needed to try it.** Without one the app runs in search-only
mode and shows the matching sections for each question. For written answers
with citations, add a key and restart:

```bash
cp .env.example .env          # then set ANTHROPIC_API_KEY in .env
docker compose up -d
```

### Loading more regulations

```bash
./scripts/load.sh 21,29              # add Food and Drugs, and Labor
./scripts/load.sh 49 --no-vectors    # keyword index only, much faster
./scripts/load.sh --all --no-vectors # every title
```

The script adds what is missing and can be re-run after an interruption. To
change what loads on first start, set `BOOTSTRAP_TITLES` in `.env` (for example
`BOOTSTRAP_TITLES=16,29`). To rebuild a title from scratch, run the loader
without `--resume`:

```bash
docker compose run --rm app python -m app.ingest --titles 16
```

A link such as `http://localhost:8080/?q=What must a written warranty disclose?`
asks the question on load. To remove everything, including the data:
`docker compose down -v`.

### How long does loading take?

Embedding runs on CPU. On a 10-core laptop it indexes roughly five passages a
second: title 16 (4,257 passages) took about 14 minutes. The whole CFR with
vectors is an overnight job; `--no-vectors` skips embedding and search then
uses BM25 alone.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Enables written answers |
| `ANSWER_MODEL` | `claude-opus-5-5` | Model that writes the answer |
| `ANSWER_EFFORT` | `low` | Reasoning effort for the answer |
| `ES_URL` | `http://localhost:9200` | Elasticsearch address |
| `ANSWERS_PER_IP` | `8` | Written answers per visitor per 10 minutes |
| `ANSWERS_PER_DAY` | `300` | Written answers per day across all visitors |
| `SEARCHES_PER_IP` | `30` | Requests per visitor per 10 minutes |
| `BOOTSTRAP_TITLES` | empty (`16` in Docker Compose) | CFR titles to load at startup if missing |
| `ES_INDEX` | `regulations` | Index name |
| `HOST_PORT` | `8080` | Local port in Docker Compose |

## Deploying

The app has also been deployed on Railway, as two services in one project:

- **elasticsearch**: built from `deploy/elasticsearch/`, which is the official
  image plus an entrypoint that fixes ownership of the mounted data volume
  (Railway mounts volumes as root, and Elasticsearch will not run as root).
  It has no public domain and is reachable only on the private network.
- **app**: built from this repo's `Dockerfile`, with `ES_URL` pointing at the
  Elasticsearch service and `BOOTSTRAP_TITLES` set, so a fresh deployment loads
  its own data in the background.

The embedding and reranking models are downloaded at image build time, so the
container starts without fetching anything.

## Limits and what I would do next

- Follow-up questions are retrieved using the current and previous question
  only. A query-rewriting step would handle longer conversations better.
- Rate-limit counters live in memory, which is right for one instance. Several
  replicas would need them in Redis.
- There is no evaluation set yet. The next step is a small set of questions
  with known governing sections, scored for retrieval hit rate and citation
  accuracy on every change.
- Appendices to parts are not indexed, only numbered sections.
- `--resume` adds missing passages; it does not refresh ones already indexed.
- Regulations change. A scheduled job would compare each title's
  `latest_amended_on` date with what is indexed and reload what moved.

## License

MIT. See [LICENSE](LICENSE).
