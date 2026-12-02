"""All settings in one place, so experiments change one line."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = PROJECT_ROOT / "data" / "raw" / "adsai_pages.jsonl"


def load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file into the environment. A variable that is already set wins.
    (A few lines instead of the python-dotenv package.)"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# Secrets (the BUas LLM server's address and key) live in the git-ignored .env file.
load_env_file(PROJECT_ROOT / ".env")

# Ollama (runs locally on http://localhost:11434): embeddings always, the answering LLM when LLM_BACKEND=ollama
EMBED_MODEL = "qwen3-embedding:0.6b"

# The answering LLM (answers and query rewriting): "ollama" = local GPU, "buas" = the BUas LLM server
# (an OpenAI-compatible API hosted for BUas students; needs BUAS_LLM_BASE_URL and BUAS_LLM_API_KEY in .env).
LLM_BACKEND = os.getenv("LLM_BACKEND", "buas")  # buas since Phase 3: as correct, far fewer made-up claims (README)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b" if LLM_BACKEND == "ollama" else "qwen3.8-27b")
BUAS_LLM_BASE_URL = os.getenv("BUAS_LLM_BASE_URL", "")
BUAS_LLM_API_KEY = os.getenv("BUAS_LLM_API_KEY", "")
# A lecturer's OpenAI-compatible server with other models (backend "lecturer"; used by course_links.py's second
# labeller, so it is a different model from the first). Address and key in .env.
LECTURER_LLM_BASE_URL = os.getenv("LECTURER_LLM_BASE_URL", "")
LECTURER_LLM_API_KEY = os.getenv("LECTURER_LLM_API_KEY", "")
# 1: add calendar facts to the prompt (calendar_facts.py): today's week or break, the student's block, and the dates of
# every week / day / block the question refers to, from calendar.yaml; the prompt counts them as a source. On by the
# student's decision although the rule said no (one dev answer worse; evals/README.md, "Phase 3 step 6"). 0 = off.
CALENDAR_FACTS = os.getenv("CALENDAR_FACTS", "1") == "1"
# The eval's local judge stays the same model whatever answers, so correctness numbers stay comparable.
JUDGE_MODEL = "qwen3:8b"

# Tracing (see tracing.py): every step of every question as an OpenTelemetry span, e.g. into a local Langfuse.
TRACING = os.getenv("TRACING", "0") == "1"
# Record questions, queries and answers in the spans (user content; off by default, as in OpenTelemetry's GenAI rules).
TRACE_CONTENT = os.getenv("TRACE_CONTENT", "0") == "1"

# Qdrant (started with `docker compose up -d`); inside docker compose the API reaches it as http://qdrant:6333
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
# Ingest applies the corpus-EDA cleaning rules (cleaning.py) and search leaves out pages tagged as templates.
# A different COLLECTION lets an experimental index exist next to the default one.
COLLECTION = os.getenv("COLLECTION", "adsai_chunks_clean")

# Chunking (characters). ~1500 chars is roughly 350-400 tokens. Every chunk starts with "Year 2 · Block B · <page
# title>" (ingest.chunk_header), so it still says where it comes from.
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# Retrieval
TOP_K = 5

# Hybrid search (see bm25.py): vector search (meaning) + BM25 keyword search (exact rare words), merged with RRF.
# Needs `python -m ragapp.bm25` once after every ingest.
BM25_MODEL = "Qdrant/bm25"  # 0.01 GB: tokenizer, English stemmer and stopwords; Qdrant computes the IDF

# The search queries come from rewrite.py: the question, an LLM expansion of its vague words, and for time questions
# the student's year/block/week (multi-query + RRF). With a reranker, student hit@5 went 47% -> 73% (README).

# Rerank (see colbert.py): hybrid search finds RERANK_CANDIDATES chunks, ColBERT (late interaction, scored inside
# Qdrant; needs `python -m ragapp.colbert` once after every ingest) re-sorts them. Chosen over a cross-encoder
# (bge-reranker-base) in the hybrid comparison: ~3.7 s per answer instead of 9.5 s, within 1-2 questions of its
# retrieval (evals/README.md).
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "30"))
# Neighbour chunks (neighbours.py): each of the TOP_K chunks the model sees also brings the NEIGHBOURS chunks before
# and after it on its page. 1 since its eval (evals/README.md, "Phase 4: neighbour chunks in the context"):
# dev right answers 7 gained / 0 lost, test 3 / 2, at 1.8x the prompt text. 0 = off.
NEIGHBOURS = int(os.getenv("NEIGHBOURS", "1"))
# Block search (retrieve.search_lists): a question with a year/block scope also gets the same searches over that
# scope's own pages (no shared pages); the reranker decides the order. Measured (evals/README.md, "Phase 4: a search
# over the block's own pages"): student questions in the top 5 11 -> 14 (dev), 9 -> 12 (test). Off by default until
# E2 re-judges it on the checked question sets: its pass rule's tolerance was set after seeing the test numbers.
BLOCK_SEARCH = os.getenv("BLOCK_SEARCH", "0") == "1"
# The block search also covers the modules the block uses (course_map.py): module pages whose inherited 'scopes'
# label names the block (store.own_pages_filter). Needs an index built with the course map. E2's third arm; 0 = off.
COURSE_MAP_SEARCH = os.getenv("COURSE_MAP_SEARCH", "0") == "1"
COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"  # 0.13 GB, 96 numbers per word piece
COLBERT_COLLECTION = f"{COLLECTION}_colbert"
BM25_COLLECTION = f"{COLLECTION}_bm25"
# Downloaded model files (git-ignored). fastembed's default is the temp folder, which Windows cleans up.
MODEL_CACHE = PROJECT_ROOT / "models"

# Student profiles (study year per user, see profile_store.py). Git-ignored: it is user data.
PROFILE_DB = Path(os.getenv("PROFILE_DB", str(PROJECT_ROOT / "data" / "profiles.sqlite3")))

# Course map (course_map.py): years, blocks/semesters and modules read from the site's folders, plus which modules
# each block's pages use (course_links.py). Git-ignored: it names course pages. Module pages inherit their blocks from
# it as a "scopes" list in the index (ingest.py), used only by the block search (store.own_pages_filter).
COURSE_MAP_DIR = PROJECT_ROOT / "data" / "course_map"
COURSE_MAP_PATH = COURSE_MAP_DIR / "course_map.json"
# The site's top-level folders that hold the shared study modules (one module = one folder directly under them).
# This is site configuration, like CORPUS_PATH: another site names its module section differently.
MODULE_SECTIONS = ("Study Content", "study-content")
