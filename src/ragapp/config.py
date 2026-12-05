"""All settings in one place, so experiments change one line."""

import os
from pathlib import Path

from ragapp import capacity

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
OLLAMA_TIMEOUT = 60  # seconds per ingest batch's embedding call; without a timeout a stuck Ollama hangs forever
# Seconds to embed a question: milliseconds once Ollama holds the model, a few seconds when it loads it first. Not cut
# by the answer deadline (llm.py), so the longest answer is ANSWER_DEADLINE_SECONDS + this: the answer slot
# (shared_state.py) and the proxy's read timeout (nginx.conf) last longer.
QUESTION_EMBED_TIMEOUT = 15
# CPU threads for each embedding (Ollama's num_thread, sent with every request; 0: Ollama's choice, one per core).
# docker-compose.yml runs several Ollama copies on one CPU: their threads together must not be more than the cores, or
# they wait for each other (loadtest/README.md, "Load test 3"). The same vectors with any number (measured there).
EMBED_THREADS = int(os.getenv("EMBED_THREADS", "0"))

# The answering LLM (answers and query rewriting): "ollama" = local GPU, "buas" = the BUas LLM server
# (an OpenAI-compatible API hosted for BUas students; needs BUAS_LLM_BASE_URL and BUAS_LLM_API_KEY in .env).
LLM_BACKEND = os.getenv("LLM_BACKEND", "buas")  # buas since Phase 3: as correct, far fewer made-up claims (evals/README.md)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b" if LLM_BACKEND == "ollama" else "qwen3.8-27b")
BUAS_LLM_BASE_URL = os.getenv("BUAS_LLM_BASE_URL", "")
BUAS_LLM_API_KEY = os.getenv("BUAS_LLM_API_KEY", "")
LLM_TIMEOUT = 120  # seconds the answering LLM may be silent, either backend (Ollama's own client waits forever)
LLM_RETRIES = 1  # tries after a server problem (no connection, timeout, 429, 5xx), within the question's deadline
# The LLM server counts as down after this many server problems in a row: for LLM_DOWN_SECONDS every question gets 503
# at once (llm.breaker), instead of holding an answer slot until its own timeout. Then calls are tried again.
LLM_DOWN_AFTER_FAILURES = 3
LLM_DOWN_SECONDS = 30
# 1: add calendar facts to the prompt (calendar_facts.py): today's week or break, the student's block, and the dates of
# every week / day / block the question refers to, from calendar.yaml; the prompt counts them as a source. On by the
# student's decision although the rule said no (one dev answer worse; evals/README.md, "Phase 3 step 6"). 0 = off.
CALENDAR_FACTS = os.getenv("CALENDAR_FACTS", "1") == "1"
# 1: for a time question ("whats due this week", "lectures tomorrow"), the student's block page's schedule for the days
# asked, dated by calendar.yaml, as one more passage (schedule.py). 0 = off.
SCHEDULE_PASSAGE = os.getenv("SCHEDULE_PASSAGE", "1") == "1"

# Tracing (see tracing.py): every step of every question as an OpenTelemetry span, e.g. into a local Langfuse.
TRACING = os.getenv("TRACING", "0") == "1"
# Record questions, queries and answers in the spans (user content; off by default, as in OpenTelemetry's GenAI rules).
TRACE_CONTENT = os.getenv("TRACE_CONTENT", "0") == "1"

# Qdrant (started with `docker compose up -d`); inside docker compose the API reaches it as http://qdrant:6333.
# 127.0.0.1, not localhost: compose publishes Qdrant on IPv4 only, and 'localhost' made the client try IPv6 first,
# which cost 2 s per Qdrant call on Windows.
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
# Qdrant's API key, in .env: docker-compose.yml starts Qdrant with it (QDRANT__SERVICE__API_KEY) and every client sends
# it (header api-key). Unset: no key is sent, for a Qdrant started without one.
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
# Ingest applies the corpus-EDA cleaning rules (cleaning.py) and search leaves out pages tagged as templates.
# A different COLLECTION lets an experimental index exist next to the default one. The name is a Qdrant alias that
# points at the live version of the collection (reindex.py); each chunk in it has its meaning, BM25 and ColBERT vectors.
COLLECTION = os.getenv("COLLECTION", "adsai_chunks_clean")

# Chunking (characters). ~1500 chars is roughly 350-400 tokens. Every chunk starts with "Year 2 · Block B · <page
# title>" (ingest.chunk_header), so it still says where it comes from.
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# Retrieval: the passages the model reads, and the most an API client may ask for. What fits the local model's 8,192
# tokens (llm.py), measured with the Qwen3 tokenizer on all 3,812 chunks: 8,192 - 1,024 for the reply - ~690 for the
# rules, student and calendar lines = ~6,450 tokens for the passages and the question. With NEIGHBOURS=1 a passage is a
# chunk and its two neighbours: ~870 tokens typically, 1,623 at most (tables, code). So 3 always fit; 5 never
# overflowed in 20,000 random draws with a normal question (0.03% with a 2,000-character one); 6 overflowed in
# 0.1-10%, 8 in 65-96%. A larger value needs a larger window, or fewer neighbours.
TOP_K = 5

# Hybrid search (see bm25.py): vector search (meaning) + BM25 keyword search (exact rare words), merged with RRF.
# Built by every reindex (`python -m ragapp.reindex`, reindex.py), with the other vectors.
BM25_MODEL = "Qdrant/bm25"  # 0.01 GB: tokenizer, English stemmer and stopwords; Qdrant computes the IDF

# The search queries come from rewrite.py: the question, an LLM expansion of its vague words, and for time questions
# the student's year/block/week (multi-query + RRF). With a reranker, student hit@5 went 47% -> 73% (src/ragapp/README.md).

# Rerank (see colbert.py): hybrid search finds RERANK_CANDIDATES chunks, ColBERT (late interaction, scored inside
# Qdrant; built by every reindex) re-sorts them. Chosen over a cross-encoder
# (bge-reranker-base) in the hybrid comparison: ~3.7 s per answer instead of 9.5 s, within 1-2 questions of its
# retrieval (evals/README.md).
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "30"))
# Neighbour chunks (neighbours.py): each of the TOP_K chunks the model sees also brings the NEIGHBOURS chunks before
# and after it on its page. 1 since its eval (evals/README.md, "Phase 4: neighbour chunks in the context"):
# dev right answers 7 gained / 0 lost, test 3 / 2, at 1.8x the prompt text. 0 = off.
NEIGHBOURS = int(os.getenv("NEIGHBOURS", "1"))
COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"  # 0.13 GB, 96 numbers per word piece
# Downloaded model files (git-ignored). fastembed's default is the temp folder, which Windows cleans up.
MODEL_CACHE = PROJECT_ROOT / "models"

# The Redis where the API keeps its question limits, answer slots and student profiles (shared_state.py), shared by
# every copy of the API: "redis://:password@host:6379/0". Required: the API does not start without it.
REDIS_URL = os.getenv("REDIS_URL", "")

# The LLM capacity: the calls a day the answering LLM server takes from this app, all API copies together. The daily
# question budget and the answer slots both follow from it (capacity.py): 900 -> 300 questions a day, 4 at once. BUas
# names no limit; the only data point is a lecturer's server that disabled an account after ~600 calls a day, and most
# questions make 2 calls, not 3, so 900 is about that level (loadtest/README.md). A server that takes more: raise this
# one number.
LLM_CALLS_PER_DAY = int(os.getenv("LLM_CALLS_PER_DAY", "900"))
for _derived in ("MAX_CONCURRENT_ANSWERS", "SERVER_QUESTIONS_PER_DAY"):  # settings of their own before capacity.py
    if os.getenv(_derived):
        raise RuntimeError(f"{_derived} follows from LLM_CALLS_PER_DAY now (capacity.py): set that instead")
# The whole server's questions a day (limits.py): a third of the calls, as a question makes at most 3
SERVER_QUESTIONS_PER_DAY = capacity.questions_per_day(LLM_CALLS_PER_DAY)
# The embedding capacity: questions a minute that all Ollama copies together embed (docker-compose.yml, ollama), with
# the API copies on the same computer. Measured with the load test, not guessed: the answers a minute where they stop
# growing when the LLM is not the limit (loadtest/README.md, "Load test 3"). Another computer, more of them, or other
# EMBEDDERS / EMBED_THREADS: measure again and set this.
EMBED_QUESTIONS_PER_MINUTE = int(os.getenv("EMBED_QUESTIONS_PER_MINUTE", "580"))  # 2 copies x 4 threads, 2 API copies
# API protections (api.py). Questions answered at the same time, by all API copies together; more get 503 at once
# instead of waiting in a queue (each makes 2-3 calls to the LLM server, one after another, so this is also the most
# calls open at that server). Enough for the worst burst the budget allows, and no more than the embedding keeps up
# with (capacity.py): past that, more would only wait at the embedder until its timeout.
MAX_CONCURRENT_ANSWERS = capacity.slots(capacity.answer_slots(SERVER_QUESTIONS_PER_DAY), EMBED_QUESTIONS_PER_MINUTE)
# Each copy's threads (api.py): one per answer slot for the answers, and this many more for the short requests
# (profile, invite code, the checks before a stream; AnyIO's own default). Redis's connection pool follows from both
# (shared_state.py).
OTHER_THREADS = 40
# How many of those one student (one invite code) may hold at once; one more gets 429 until an answer is done. 1: the
# chat page and the extension send one question at a time (the send button waits for the answer), so a student only
# reaches a second at once from a second tab or device, and with 4 slots at least 4 students are always served. 2
# would let a single code hold half of the slots.
STUDENT_CONCURRENT_ANSWERS = int(os.getenv("STUDENT_CONCURRENT_ANSWERS", "1"))
# Seconds one question may spend on all its LLM calls together (2-3: follow-up rewrite, query expansion, answer); past
# it the answer fails (503) and frees its slot. Without it, a hanging LLM server would hold every slot for minutes.
ANSWER_DEADLINE_SECONDS = float(os.getenv("ANSWER_DEADLINE_SECONDS", "90"))
# Question limits (limits.py) per student (their invite code), next to the server's (SERVER_QUESTIONS_PER_DAY, above).
# A student's daily limit must stay below the server's (limits.py refuses to start otherwise).
# Past a limit: 429 with a message saying when to try again. Sizes (loadtest/README.md): a student's day is one long
# study session (~30 questions), and the server's budget holds ten of those, for ~30 codes (overbooked: not every
# student asks every day).
USER_QUESTIONS_PER_MINUTE = int(os.getenv("USER_QUESTIONS_PER_MINUTE", "10"))
USER_QUESTIONS_PER_DAY = int(os.getenv("USER_QUESTIONS_PER_DAY", "30"))
# 1: the API accepts `today` and `block` from the client, to try other dates and blocks (tests, demos). Off in a real
# deployment: the date and block come from the server's clock. `year` is always accepted: it is the student's own
# study year (the browser extension sends it because it has no cookie).
TEST_OVERRIDES = os.getenv("TEST_OVERRIDES", "0") == "1"
# The largest request body the API reads, in bytes; a larger one gets 413 before it is read (FastAPI's max_body_size).
# Field limits (question length, turns of history) only apply after the whole body is in memory and parsed. 256 KiB
# holds the largest question the fields accept (2,000 characters and 20 turns of history: ~205 KB of plain text).
MAX_REQUEST_BYTES = int(os.getenv("MAX_REQUEST_BYTES", str(256 * 1024)))
# 1: serve the API's own documentation (/docs, /redoc, /openapi.json). Off by default: it lists every route and field
# to anyone who can reach the API; on for development.
API_DOCS = os.getenv("API_DOCS", "0") == "1"
