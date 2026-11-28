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

# Qdrant (started with `docker compose up -d`)
QDRANT_URL = "http://localhost:6333"
# Apply the corpus-EDA cleaning rules at ingest (see cleaning.py). Needs a re-ingest when changed.
# On by default since the Phase 2 dev comparison (see README): same retrieval, tidier context.
CLEAN_CORPUS = os.getenv("CLEAN_CORPUS", "1") == "1"
# Separate collections let both indexes exist side by side; the default follows CLEAN_CORPUS.
COLLECTION = os.getenv("COLLECTION", "adsai_chunks_clean" if CLEAN_CORPUS else "adsai_chunks")
# Leave chunks of pages tagged page_type="template" out of search (only exists in a cleaned index).
EXCLUDE_TEMPLATES = os.getenv("EXCLUDE_TEMPLATES", "1") == "1"

# Chunking (characters). ~1500 chars is roughly 350-400 tokens.
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# Put "Year 2 · Block B · <page title>" at the top of every chunk before embedding,
# so a chunk still says where it comes from. Needs a re-ingest when changed.
# On by default since experiment 1 (see README results). Turn off for comparison:
#   CHUNK_HEADERS=0 uv run python -m ragapp.ingest
CHUNK_HEADERS = os.getenv("CHUNK_HEADERS", "1") == "1"
# Add the page's headings in force where the chunk starts: "... · DataLab Tasks › Task 11 › Deliverables". Off until
# measured (evals/README.md, "Heading path in chunk headers"); test it in its own collection:
#   CHUNK_HEADINGS=1 COLLECTION=adsai_chunks_clean_headings uv run python -m ragapp.ingest
CHUNK_HEADINGS = os.getenv("CHUNK_HEADINGS", "0") == "1"

# Retrieval
TOP_K = 5

# Hybrid search (see bm25.py): vector search (meaning) + BM25 keyword search (exact rare words), merged with RRF.
# Needs `python -m ragapp.bm25` once after every ingest.
# On by default since the hybrid comparison (see README): page-style hit@1 64% -> 75% without a reranker, +0.3 s.
HYBRID = os.getenv("HYBRID", "1") == "1"
BM25_MODEL = "Qdrant/bm25"  # 0.01 GB: tokenizer, English stemmer and stopwords; Qdrant computes the IDF

# If the question names a year/block ("Year 2 Block B ..."), only search that year/block
# plus pages that belong to no year (all the shared Study Content).
# On by default since experiment 2 (see README results).
FILTER_BY_QUESTION_YEAR = os.getenv("FILTER_BY_QUESTION_YEAR", "1") == "1"
# The search queries come from rewrite.py: the question, an LLM expansion of its vague words, and for time questions
# the student's year/block/week (multi-query + RRF). With a reranker, student hit@5 went 47% -> 73% (README).

# Rerank (see colbert.py): hybrid search finds RERANK_CANDIDATES chunks, ColBERT (late interaction, scored inside
# Qdrant; needs `python -m ragapp.colbert` once after every ingest) re-sorts them. Chosen over a cross-encoder
# (bge-reranker-base) in the hybrid comparison: ~3.7 s per answer instead of 9.5 s, within 1-2 questions of its
# retrieval (evals/README.md).
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "30"))
COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"  # 0.13 GB, 96 numbers per word piece
COLBERT_COLLECTION = f"{COLLECTION}_colbert"
BM25_COLLECTION = f"{COLLECTION}_bm25"
# Downloaded model files (git-ignored). fastembed's default is the temp folder, which Windows cleans up.
MODEL_CACHE = PROJECT_ROOT / "models"

# Student profiles (study year per user, see profile_store.py). Git-ignored: it is user data.
PROFILE_DB = Path(os.getenv("PROFILE_DB", str(PROJECT_ROOT / "data" / "profiles.sqlite3")))
