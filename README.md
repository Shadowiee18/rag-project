# Local RAG study assistant

A question-answering system over a university programme's course site: 506 login-protected pages covering three
study years. A student asks "is using an LLM allowed for the assignment?" or "what is due this week?" and gets a
short answer with numbered citations to the course pages, or "I don't know" when the pages don't say.

![The chat page: a Year 2 student asks five calendar questions, including a follow-up ("And when does it end?"); each answer streams in with numbered source cards](assets/demo.gif)

*The source titles are blurred: the course pages are login-protected.*

Search runs on one desktop PC (8 GB GPU): the embeddings, the vector database and the rerankers. By default the
answer is written by a 27B model on the university's own LLM service, which receives the question and the retrieved
page excerpts. With `LLM_BACKEND=ollama` a local 8B model answers instead, and nothing leaves the machine.

The project is built evaluation-first: every retrieval change was measured on a fixed question set before it was
kept, and several ideas were dropped because the numbers said so. The full record is in
[evals/README.md](evals/README.md).

## At a glance

- **Pipeline**: the LLM adds synonyms to the question → hybrid search (vectors + BM25 keywords) within the student's
  year and block → ColBERT reranking → neighbouring chunks and calendar facts added → a 27B model answers with
  numbered citations, or "I don't know".
- **Product**: follow-up questions ("and when is it due?"), answers streamed while they are written, a chat page that
  remembers the study year, `/health`, tracing in Langfuse, and one command to start it all (`docker compose up -d`).

How well it answers (development split, 29 November baseline; student labels checked by two blind labellers,
answers graded by two blind graders):

| | Right |
|---|---|
| Page-style questions (written from the pages, in their words) | 27 of 28 |
| Real student questions (short, vague, date-dependent) | **5 of 14** answerable |
| Calendar questions: which week, dates of a week, breaks, when the next block starts (templates, every year and block) | 117 of 117 |
| Follow-ups: "And when does it end?" after "When does the next block start?" | 7 of 7 (0 of 7 without the rewrite) |

### What fails, and why

The 9 student questions it gets wrong, by where the answer was lost:

| Where it goes wrong | Questions | Why |
|---|---|---|
| The right page is not in the top 5 | 6 | 3 schedule questions rank it 6th to 8th, below pages shared by all blocks; 3 rules questions use words the page does not (a wording gap) |
| Page found, but not the sentence with the answer | 1 | chunks are a fixed 1,500 characters; the answer sits outside the one retrieved |
| The model has the text and still answers wrongly | 2 | |

Retrieval loses most of them, so that is where the next work belongs (query rewriting for the wording gap,
heading-aware chunks), not in a bigger answering model.

### Tried, measured, not adopted

| Idea | Measured | Why it was dropped |
|---|---|---|
| **Block search**: a second search over the asking block's own pages | right page in the top 5: student questions 11 → 14 of 17, "what do we have next block?" 4 → 18 of 18. But answers: of 13 that changed, right 4 → 5, wrong 5 → 4 | below the rule fixed before the run (at least 3 more right answers): the block's own pages also push useful shared pages out of the model's context |
| **Course map**: which modules each block uses, read from the block pages by LLMs (two labellers, a third on disputes, a verifier), used to widen the block search | against block search alone: student top 5 14 → 13, next block 18 → 13. An independent audit rejected 37 of 100 kept links | the wider search crowds out the block's own pages. And two labellers agreeing (kappa 0.79) hid a shared mistake: generic phrases in project briefs counted as "uses this module" |
| **LightRAG** (graph RAG: an LLM turns every chunk into entities and relations) | pilot on 30 pages: 144 LLM calls, about 2.4M tokens, a graph of 2,076 entities. Whole site: about 2,700 calls and 45M tokens | index cost: the full build stopped when the token budget ran out, before any eval. The code is kept on its own branch, not merged |

The block search and course map code was removed from the main code path once decided; it is kept at the git tag
`archive/course-map-block-search`. More ideas that were measured and dropped (an intent label, heading paths in chunk
headers, a cross-encoder on the critical path) are in [evals/README.md](evals/README.md).

## Results

Every before/after table, per experiment: [evals/README.md → Results summary](evals/README.md#results-summary).

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        P[Course pages<br/>JSONL] --> C[Cleaning<br/>dedupe, drop near-empty,<br/>tag templates]
        C --> K[1500-char chunks<br/>+ metadata in the text:<br/>'Year · Block · title']
        K --> V[(One Qdrant collection:<br/>per chunk a dense qwen3-embedding,<br/>a BM25 sparse and ColBERT token vectors)]
    end
    subgraph Query
        Q[Question<br/>+ year, block, date] --> F[Metadata filter<br/>year/block]
        F --> R[Query expansion<br/>+ current block week]
        R --> H[Vector + BM25 search<br/>per query, merged with RRF]
        H --> X[ColBERT rerank<br/>30 → 5 chunks]
        X --> G[LLM answer: qwen3.8-27b on BUas<br/>or local qwen3:8b; with citations<br/>or 'I don't know']
    end
    V -.-> H
    V -.-> X
```

Why each step is there, with the number that kept it: [src/ragapp/README.md](src/ragapp/README.md#the-pipeline-steps-and-why-each-one-is-there).

## Evaluation

The method (question sets, splits, metrics, judges, CI): [evals/README.md → Method](evals/README.md#method).

## Capacity

How hard and how much the app uses the shared LLM server, and the load test: [loadtest/README.md](loadtest/README.md).

## Known limitations

- **Not run for real users** (two rounds of three blind code reviews, 6/10 overall): no BUas login, so access is by
  invite codes, which a student could pass on (a passed-on code shares that student's limits, it makes no new ones); a reindex holds
  every chunk in memory while it builds, and keeps two versions of the index on disk; the API reads the raw pages file to find a week's timeline row; docker compose runs two copies
  of the API behind one nginx on one computer, so that computer, its Qdrant and its Redis can still each stop
  everything (several machines would need Qdrant and Redis replicated, and the proxy in front of them).
- **A block's own timetable** ("do I have lectures tomorrow?", "when is my next feedback session?") fails: those
  sessions are on each block's pages, not in the academic calendar the code reads, and the right schedule chunk is
  hard to retrieve.
- **Weeks, breaks and other blocks**: with calendar facts (on since Phase 3 step 6: code looks up the dates a question
  refers to and gives them to the model) every week, break, week-dates and next-block-start question in the
  behavioural suite is right (117/117, was 68), and 13/13 in other wordings. Still open: a "next / last block"
  question finds that block's page first in only 3 of 18 cases, because shared pages outrank it.
- **Small and lopsided evaluation sets** (28 and 15 answerable questions on development): differences of one or two
  questions are noise (`compare.py` puts p-values on them), and the questions cover mostly Year 2 Block B and the
  shared pages. Generated questions don't fix this on their own: written by Claude with the page in view, they were
  far easier to retrieve than real ones (93% vs 65% right page in the top 5). 8 of the 14 parts of the site
  (blocks, semesters, year pages and shared pages) have no development question, and none asks for a person or contact.
- **The test split was partly seen**: some test questions were read in an early run, before the split was made.
- **Answer correctness is judged by LLMs** only; no human labels. Two independent Claude graders agree on 41 of 42
  answers, but they are the same model and can share a blind spot. The local judge also changes about 1 in 100
  labels when the same answer is graded twice.

## Roadmap

1. **More evaluation questions** for every year and block, generated blind (the writer sees only a page title and a
   student persona, never the text) and checked against the real questions for length, word overlap and how often
   search finds them; plus "should decline" questions and their fair look-alikes for the behaviour grading.
2. **Block timetables in code**: read each block's dated sessions from its pages, as the academic calendar already
   is, and check in code that dates, links and numbers in an answer appear in its sources.
3. **Operations**: the eval as a CI gate on model and prompt changes, and a load test (Ollama vs vLLM). Done: tracing
   (Langfuse), streaming answers, the API container, `/health`, a load test of our side with a fake LLM (Capacity).

## Running it

Requirements: Docker, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) (local embeddings, about
1.2 GB of GPU memory). The answers come from the BUas LLM service by default (a BUas account, campus network or VPN);
`LLM_BACKEND=ollama` answers fully locally with `qwen3:8b` instead (NVIDIA GPU with 8 GB). The rerankers run on the CPU.

The course pages are not in the repository (they are behind a login). To use your own documents, put one JSON object
per line in `data/raw/adsai_pages.jsonl`:

```json
{"id": "Year2/BlockB/Deadlines", "text": "...", "source": "https://...", "metadata": {"title": "Deadlines", "section": "...", "year": "Year2", "block": "BlockB"}}
```

Replacing the file safely and reindexing: [src/ragapp/README.md](src/ragapp/README.md#indexing).

Two secrets go in a git-ignored `.env` file in the project folder before the first start (`docker compose` refuses
to start without them; each at least 32 random characters, e.g. from
`uv run python -c "import secrets; print(secrets.token_urlsafe(32))"`):

```
QDRANT_API_KEY=...   # Qdrant asks it on every request; the API, indexing and evals send it (read from .env)
REDIS_PASSWORD=...   # Redis asks it of every client; compose puts it in the API's REDIS_URL
REDIS_URL=redis://:<the REDIS_PASSWORD>@127.0.0.1:6379/0   # only for the API outside Docker (compose sets its own)
```

The proxy serves HTTPS and needs a certificate in `infra/proxy/certs` (git-ignored): `fullchain.pem` and
`privkey.pem`. On a server, one for its name from a certificate authority (Let's Encrypt's certbot writes these two
files). On this computer, a self-signed one does (the browser warns once; PowerShell, with an image compose pulls
anyway):

```
docker run --rm -v "${PWD}/infra/proxy/certs:/certs" --entrypoint openssl qdrant/qdrant:v1.20.2 req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" -keyout /certs/privkey.pem -out /certs/fullchain.pem
```

```
uv sync
ollama pull qwen3:8b && ollama pull qwen3-embedding:0.6b
docker compose up -d ollama && docker compose exec ollama ollama pull qwen3-embedding:0.6b   # once
docker compose up -d                       # Qdrant, Redis, Ollama + the API: https://localhost:8443 (or http://localhost:8000)
docker compose exec api python -m ragapp.invites create 3   # invite codes: the chat page asks for one (see below)

uv run python -m ragapp.reindex            # clean, chunk, embed; keyword and reranker indexes; switch (~5 min)
uv run python -m ragapp.reindex --update   # later: embed only the pages that changed, into the live version

uv run python -m ragapp.rag "is using an llm allowed" --year Year2   # block from today's date, or --block BlockB
uv run uvicorn ragapp.api:app --port 8001  # or the API outside Docker (needs REDIS_URL in .env, see below)
uv run ruff check                          # error checks only, as CI runs them
uv run pytest
```

What that starts (the proxy, `/health`, hardening, logs and metrics) and tracing in Langfuse: [infra/README.md](infra/README.md). The API, invite codes, limits and every setting: [src/ragapp/README.md](src/ragapp/README.md#the-api). The Chrome side panel: [extension/README.md](extension/README.md).

## Stack

| Part | Choice |
|---|---|
| LLM | `qwen3:8b` (4-bit) via Ollama, or a BUas-hosted model (`qwen3.8-27b`) via its OpenAI-compatible API |
| Orchestration | LangChain: `ChatOllama` / `ChatOpenAI`, `ChatPromptTemplate`, a custom `BaseRetriever` over the Qdrant search |
| Embeddings | `qwen3-embedding:0.6b`, 1024 dimensions, via Ollama |
| Vector database | Qdrant 1.20 in Docker: one collection with a dense, a sparse (BM25) and a multi-vector (ColBERT) vector per chunk, searched with one Query API call |
| Shared state | Redis 8 in Docker (redis-py; fakeredis in the tests): question limits, answer slots, profiles |
| Reranker | fastembed (ONNX Runtime, CPU): `answerai-colbert-small-v1` (ColBERT) |
| API | FastAPI |
| Tracing | OpenTelemetry (OTLP), self-hosted Langfuse |
| Tooling | uv, pytest, Ruff, GitHub Actions |

## Repository layout

```text
src/ragapp/
├── ingest.py, chunking.py, cleaning.py   # indexing: load, clean, chunk, embed, store
├── bm25.py, colbert.py                   # the two extra indexes; ColBERT reranking
├── reindex.py                            # build a new version and switch the alias; or update changed pages
├── student.py, rewrite.py                # who is asking and when; query expansion
├── expansion_cache.py                    # expansions already written, reused from Redis for 30 days
├── profile.py, profile_store.py          # study year once per academic year; saved profiles (Redis)
├── retrieve.py                           # filter, hybrid search, RRF; the LangChain retriever
├── generate.py, llm.py                   # answer prompt template; chat models (Ollama / BUas)
├── rag.py, api.py, health.py             # the whole pipeline; HTTP API (streaming); /health
├── limits.py, answer_slots.py            # question limits per user, address and day; answers at a time
├── shared_state.py                       # REDIS_URL: limits, slots, profiles (and the expansion cache) in Redis
├── tracing.py                            # one OpenTelemetry span per pipeline step
├── chat.html                             # the chat page the API serves at /
└── config.py                             # every switch in one place
Dockerfile, docker-compose.yml            # the API image (code only) and the one-command start with Qdrant, Redis
extension/                                # Chrome extension: the chat in the side panel, calling the API
infra/langfuse/                           # self-hosted Langfuse: setup script and our compose override
evals/                                    # eval runner, re-grader, judge rubric, result summaries
loadtest/                                 # load test: a fake LLM server and N simulated students (Capacity)
analysis/corpus_eda.py                    # corpus analysis that the cleaning rules come from
tests/                                    # unit tests (no LLM, database or course data needed)
```
