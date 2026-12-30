import os

ES_URL = os.getenv("ES_URL", "http://localhost:9200")
INDEX = os.getenv("ES_INDEX", "regulations")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIMS = 384

ANSWER_MODEL = os.getenv("ANSWER_MODEL", "claude-opus-5-5")
ANSWER_EFFORT = os.getenv("ANSWER_EFFORT", "low")

ECFR_API = "https://www.ecfr.gov/api/versioner/v1"
# Commercial practices, banking, food and drugs, labor, transportation
DEFAULT_TITLES = [16, 12, 21, 29, 49]

TOP_K = 8            # sections handed to the model
FULL_SECTIONS = 3    # how many of the best sections are passed in full
SECTION_WINDOW = 7   # passages either side of the match for a very long section
CANDIDATES = 40      # per retriever, before fusion
CHUNK_CHARS = 2000   # long sections are split on paragraph boundaries
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANK_POOL = 40     # fused candidates scored by the reranker

# Limits for a public deployment. Written answers cost money, search does not,
# so when a limit is hit the app falls back to search-only for that request.
MAX_QUESTION_CHARS = 500
MAX_HISTORY_CHARS = 2000   # per earlier turn sent back by the browser
MAX_BODY_BYTES = 64 * 1024
SEARCH_SLOTS = 2          # searches allowed to run at once (each is CPU-heavy)
ANSWERS_PER_IP = int(os.getenv("ANSWERS_PER_IP", "8"))          # per 10 minutes
ANSWERS_PER_DAY = int(os.getenv("ANSWERS_PER_DAY", "300"))      # all visitors
SEARCHES_PER_IP = int(os.getenv("SEARCHES_PER_IP", "30"))       # per 10 minutes
# Comma-separated CFR titles to load at startup when they are missing, e.g. "16,29".
BOOTSTRAP_TITLES = os.getenv("BOOTSTRAP_TITLES", "")
