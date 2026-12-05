<div align="center">

# Local RAG study assistant

**Ask a course site a question. Get a short answer with numbered citations, or "I don't know" when the pages don't say.**

[![tests](https://github.com/Shadowiee18/rag-project/actions/workflows/tests.yml/badge.svg)](https://github.com/Shadowiee18/rag-project/actions/workflows/tests.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-hybrid%20%2B%20ColBERT-DC244C)
![Redis](https://img.shields.io/badge/Redis-8-DC382D?logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/docker%20compose-one%20command-2496ED?logo=docker&logoColor=white)

[Results](#results) · [How it works](#how-it-works) · [Capacity](#capacity) · [Running it](#running-it) · [Evaluation log](evals/README.md)

<img src="assets/demo.gif" width="600" alt="The chat page: a Year 2 student asks how much of a course book to read, then a follow-up (&quot;how do i pick the other chapters?&quot;), how large the context window of the university's LLMs is, and where to park, which the course pages do not say, so it answers that it does not know; each answer streams in with numbered source cards">

<sub>The source titles are blurred: the course pages are login-protected.</sub>

</div>

A question-answering system over a university programme's course site: 506 login-protected pages covering three
study years. A student asks "is using an LLM allowed for the assignment?" or "what is due this week?" and gets a
short answer with numbered citations to the course pages, or "I don't know" when the pages don't say.

Search runs on one desktop PC (8 GB GPU): the embeddings, the vector database and the reranker. By default the
answer is written by a 27B model on the university's own LLM service, which receives the question and the retrieved
page excerpts. With `LLM_BACKEND=ollama` a local 8B model answers instead, and nothing leaves the machine.

The project is built evaluation-first: every retrieval change was measured on a fixed question set before it was
kept, and several ideas were dropped because the numbers said so. The full record is in
[evals/README.md](evals/README.md).

**Status: finished (December 2026).** No further work is planned; what would come next is under
[If it were continued](#if-it-were-continued).

## Results

<table>
<tr>
<td align="center" width="20%"><h2>27 / 28</h2>page-style questions right<br><sub>written from the pages, in their words</sub></td>
<td align="center" width="20%"><h2>117 / 117</h2>calendar questions right<br><sub>which week, dates of a week, breaks, next block start</sub></td>
<td align="center" width="20%"><h2>7 / 7</h2>follow-ups right<br><sub>0 of 7 without the rewrite</sub></td>
<td align="center" width="20%"><h2>48 / 51</h2>answers faithful to their sources<br><sub>37 with the local 8B model</sub></td>
<td align="center" width="20%"><h2>8-9 / 14</h2>real student questions right<br><sub>of 14 answerable; short, vague, date-dependent; 4-5 before the week plan</sub></td>
</tr>
</table>

<sub>Development split, 29 November baseline; student questions: the Phase 7 run of 5 December (two blind graders: 9 and 8). Student labels checked by two blind labellers, answers graded by two blind graders. Faithfulness: Phase 3 run, all 51 development answers.</sub>

### What fails, and why

At the 29 November baseline, the 9 student questions it got wrong, by where the answer was lost:

| Where it goes wrong | Questions | Why |
|---|---|---|
| The right page is not in the top 5 | 6 | 3 schedule questions rank it 6th to 8th, below pages shared by all blocks; 3 rules questions use words the page does not (a wording gap) |
| Page found, but not the sentence with the answer | 1 | chunks are a fixed 1,500 characters; the answer sits outside the one retrieved |
| The model has the text and still answers wrongly | 2 | |

Retrieval lost most of them, so that is where the work went, not into a bigger answering model. The schedule
questions got their own step (Phase 7): a time question ("whats due this week", "lectures tomorrow") gets the student's
block page week plan, dated by the calendar, as a passage. Student questions right on development went from 5 to 9 by
one blind grader and 4 to 8 by the other, none worse; on the test split from 5 to 6 by both. The wording gap is
still open.

<details>
<summary><b>Tried, measured, not adopted</b>: block search, a course map, LightRAG</summary>

| Idea | Measured | Why it was dropped |
|---|---|---|
| **Block search**: a second search over the asking block's own pages | right page in the top 5: student questions 11 → 14 of 17, "what do we have next block?" 4 → 18 of 18. But answers: of 13 that changed, right 4 → 5, wrong 5 → 4 | below the rule fixed before the run (at least 3 more right answers): the block's own pages also push useful shared pages out of the model's context |
| **Course map**: which modules each block uses, read from the block pages by LLMs (two labellers, a third on disputes, a verifier), used to widen the block search | against block search alone: student top 5 14 → 13, next block 18 → 13. An independent audit rejected 37 of 100 kept links | the wider search crowds out the block's own pages. And two labellers agreeing (kappa 0.79) hid a shared mistake: generic phrases in project briefs counted as "uses this module" |
| **LightRAG** (graph RAG: an LLM turns every chunk into entities and relations) | pilot on 30 pages: 144 LLM calls, about 2.4M tokens, a graph of 2,076 entities. Whole site: about 2,700 calls and 45M tokens | index cost: the full build stopped when the token budget ran out, before any eval. The code is kept on its own branch, not merged |

The block search and course map code was removed from the main code path once decided; it is kept at the git tag
`archive/course-map-block-search`. More ideas that were measured and dropped (an intent label, heading paths in chunk
headers, a cross-encoder on the critical path) are in [evals/README.md](evals/README.md).

</details>

Every before/after number, per experiment, is in [evals/README.md → Results summary](evals/README.md#results-summary).

## How it works

```mermaid
flowchart TB
    subgraph Indexing
        P[Course pages<br/>JSONL] --> C[Cleaning<br/>dedupe, drop near-empty,<br/>tag templates]
        C --> K[1500-char chunks<br/>+ metadata in the text:<br/>'Year · Block · title']
        K --> V[(One Qdrant collection behind an alias:<br/>per chunk a dense qwen3-embedding,<br/>a BM25 sparse and ColBERT token vectors)]
    end
    subgraph Query
        Q[Question<br/>+ earlier turns, year, block, date] --> S[Follow-up rewrite<br/>into a question that stands alone<br/>only when there are earlier turns]
        S --> R[Query expansion<br/>LLM synonyms, cached in Redis;<br/>+ year · block · week for time questions]
        R --> H[One Qdrant query<br/>year/block filter, vector + BM25 per query,<br/>RRF → 30 → ColBERT rerank → 5 chunks]
        H --> N[Neighbour chunks<br/>the chunk before and after,<br/>merged into one passage per page]
        N --> G[LLM answer: qwen3.8-27b on BUas<br/>or local qwen3:8b; with citations<br/>or 'I don't know']
        CF[Calendar facts<br/>dates looked up in calendar.yaml,<br/>by code, no LLM] --> G
    WP[Week plan, for time questions<br/>the block page's plan, dated by<br/>calendar.yaml, by code, no LLM] --> G
    end
    V -.-> H
    V -.-> N
    classDef data fill:#e8f1fb,stroke:#3b6fb6,color:#10243e
    classDef search fill:#fdf1e3,stroke:#c77b16,color:#3d2504
    classDef answer fill:#e6f5ea,stroke:#2f8a4c,color:#0f2e18
    class P,C,K,V,CF,WP data
    class Q,S,R,H,N search
    class G answer
    style Indexing fill:transparent,stroke:#8b949e,stroke-dasharray:4 3
    style Query fill:transparent,stroke:#8b949e,stroke-dasharray:4 3
```

- **Pipeline**: a follow-up is first rewritten into a question that stands alone → the LLM adds synonyms (cached) →
  hybrid search (vectors + BM25 keywords) within the year and block the question is about, else the student's own →
  ColBERT reranking → neighbouring chunks, calendar facts and, for a time question, the block's week plan added → a
  27B model answers with numbered citations, or "I don't know".
- **Product**: follow-up questions ("and when is it due?"), answers streamed while they are written, a chat page that
  remembers the study year, `/health`, tracing in Langfuse, and one command to start it all (`docker compose up -d`).

Why each step is there, with the number that kept it: [src/ragapp/README.md](src/ragapp/README.md#the-pipeline-steps-and-why-each-one-is-there).

## Capacity

The answering LLM runs on a server BUas shares with every student, so the app limits how hard and how much it uses it:

| Budget | What it means |
|---|---|
| **2 LLM calls** a question | the expansion and the answer; 3 once a chat has earlier turns (the follow-up rewrite runs first); one fewer when the expansion is already in the cache |
| **4 answer slots** | at most 4 requests open at the BUas server at any moment, **1 per invite code**; ≈ 37 questions a minute (measured: 40); a question that finds every slot taken is refused at once |
| **300 questions a day** | for the whole server; **30 per invite code**; a question refused, or failed because a service was down, is not counted |

The slots and the daily budget both follow from one setting, the LLM capacity (`LLM_CALLS_PER_DAY` = 900 calls a day):
a third of it is the day's questions, and the slots are the fewest that serve the worst burst that budget allows.

A load test with a fake LLM (up to 16 simulated students) never saw more than 4 calls at the LLM server, and an
answered question was as fast with 16 students as with 2. A second one raised the capacity to 32 slots: one API copy
answered all of them (~340 a minute, none refused at 32 students), and 2 or 4 copies on the same computer added
nothing. The app's own next limit is embedding the question on the CPU. Two Ollama copies behind a least-busy
balancer now share it, and the answer slots never exceed what the embedding keeps up with: ~520-620 answers a minute
on this computer, more than ten times today's ceiling; past that only more machines help. The sizing and the load
tests: [loadtest/README.md](loadtest/README.md).

## Running it

Requirements: Docker, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) (local embeddings, about
1.2 GB of GPU memory). The answers come from the BUas LLM service by default (a BUas account, campus network or VPN);
`LLM_BACKEND=ollama` answers fully locally with `qwen3:8b` instead (NVIDIA GPU with 8 GB). The reranker runs on the CPU.

> [!NOTE]
> The course pages are not in the repository (they are behind a login). To use your own documents, put one JSON object
> per line in `data/raw/adsai_pages.jsonl`:
>
> ```json
> {"id": "Year2/BlockB/Deadlines", "text": "...", "source": "https://...", "metadata": {"title": "Deadlines", "section": "...", "year": "Year2", "block": "BlockB"}}
> ```

#### 1. Secrets in `.env`

Three secrets go in a git-ignored `.env` file in the project folder before the first start (`docker compose` refuses
to start without them; each at least 32 random characters, e.g. from
`uv run python -c "import secrets; print(secrets.token_urlsafe(32))"`). With the default `LLM_BACKEND=buas` the API
also needs the BUas LLM service's address and key, and does not start without them:

```ini
QDRANT_API_KEY=...   # Qdrant asks it on every request; the API, indexing and evals send it (read from .env)
REDIS_PASSWORD=...   # Redis asks it of every client; compose puts it in the API's REDIS_URL
REDIS_URL=redis://:<the REDIS_PASSWORD>@127.0.0.1:6379/0   # only for the API outside Docker (compose sets its own)
OFFSITE_SECRET_KEY=...   # the key of the bucket the backups are copied to (infra/README.md, "Backups")
BUAS_LLM_BASE_URL=...   # the BUas LLM service (campus network or VPN); not needed with LLM_BACKEND=ollama
BUAS_LLM_API_KEY=...
```

#### 2. A certificate for the proxy

The proxy serves HTTPS and needs a certificate in `infra/proxy/certs` (git-ignored): `fullchain.pem` and
`privkey.pem`. On a server none is needed: `docker-compose.prod.yml` has nginx get and renew one itself, from Let's
Encrypt ([infra/README.md](infra/README.md#on-a-server-https-with-a-certificate-nginx-gets-itself)). On this computer,
a self-signed one does (the browser warns once; PowerShell, with an image compose pulls anyway):

```powershell
docker run --rm -v "${PWD}/infra/proxy/certs:/certs" --entrypoint openssl qdrant/qdrant:v1.20.2 req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" -keyout /certs/privkey.pem -out /certs/fullchain.pem
```

#### 3. Start it, build the index, ask

```bash
uv sync
ollama pull qwen3:8b && ollama pull qwen3-embedding:0.6b
docker compose up -d ollama && docker compose exec ollama ollama pull qwen3-embedding:0.6b   # once
docker compose up -d                       # Qdrant, Redis, two Ollama copies, two API copies, the nginx proxy, Prometheus, Alertmanager, backups: https://localhost:8443 (or http://localhost:8000)
docker compose exec api python -m ragapp.invites create 3   # invite codes: the chat page asks for one (src/ragapp/README.md)

uv run python -m ragapp.reindex            # clean, chunk, embed; keyword and reranker vectors; switch (~10 min)
uv run python -m ragapp.reindex --update   # later: embed only the pages that changed, into the live version

uv run python -m ragapp.rag "is using an llm allowed" --year Year2   # block from today's date, or --block BlockB
uv run uvicorn ragapp.api:app --port 8001  # or the API outside Docker (needs REDIS_URL in .env, see above)
uv run ruff check                          # error checks only, as CI runs them
uv run pytest
```

What that starts (the proxy, `/health`, hardening, logs, Prometheus and its alerts, daily backups) is in
[infra/README.md](infra/README.md), with the commands for the running stack: `python infra/ops.py deploy` (a new
version, one copy at a time), `alerts`, `backups`, `restore-redis` and `restore-qdrant`. The
API, invite codes, limits and every setting in [src/ragapp/README.md](src/ragapp/README.md#the-api). Optional: the
chat in Chrome's side panel ([extension/](extension/README.md)) and tracing in Langfuse
([infra/](infra/README.md#tracing-optional-every-step-of-every-question-in-langfuse)).

## Stack

| Part | Choice |
|---|---|
| LLM | `qwen3.8-27b` on the BUas LLM service via its OpenAI-compatible API (default), or `qwen3:8b` (4-bit) locally via Ollama |
| Orchestration | LangChain: `ChatOllama` / `ChatOpenAI`, `ChatPromptTemplate`, a custom `BaseRetriever` over the Qdrant search, a `BaseDocumentTransformer` for the neighbour chunks |
| Embeddings | `qwen3-embedding:0.6b`, 1024 dimensions, via Ollama |
| Vector database | Qdrant 1.20 in Docker: one collection with a dense, a sparse (BM25) and a multi-vector (ColBERT) vector per chunk, searched with one Query API call |
| Shared state | Redis 8 in Docker (redis-py; fakeredis in the tests): invite codes (hashed), question limits, answer slots, profiles, the expansion cache |
| Reranker | fastembed (ONNX Runtime, CPU): `answerai-colbert-small-v1` (ColBERT) |
| API | FastAPI |
| Tracing | OpenTelemetry (OTLP), self-hosted Langfuse |
| Tooling | uv, pytest, Ruff, GitHub Actions |

## Known limitations

- **Not run for real users** (six rounds of three blind code reviews; the last scored 6/10 overall from all three,
  before the alert mail, the offsite backups, the production setup and the embedding copies were added): no BUas login, so access is by
  invite codes, which a student could pass on (a passed-on code shares that student's limits, it makes no new ones); a reindex holds
  every chunk in memory while it builds, and keeps two versions of the index on disk; docker compose runs two copies
  of the API behind one nginx on one computer, so that computer, its Qdrant and its Redis can still each stop
  everything (several machines would need Qdrant and Redis replicated, and the proxy in front of them).
- **A block's own timetable** ("do I have lectures tomorrow?", "when is my next feedback session?") is answered from
  the block page's week plan since Phase 7, but only from today to the end of next week, so "which tasks do I have
  left" misses the later weeks; answers still leave out the self-study listed outside the day plans; and 3 of the 10
  block pages (Year 2 Block D, the Year 3 semesters) have no week plan the code can read.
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

## If it were continued

1. **More evaluation questions** for every year and block, generated blind (the writer sees only a page title and a
   student persona, never the text) and checked against the real questions for length, word overlap and how often
   search finds them; plus "should decline" questions and their fair look-alikes for the behaviour grading.
2. **The wording gap**: student words the page does not use ("vpn?"), the largest group of wrong answers left.
3. **Block timetables**: the week plan beyond next week, and for the block pages written in another form; then check
   in code that dates, links and numbers in an answer appear in its sources.
4. **Operations**: the eval as a CI gate on model and prompt changes. Done: tracing (Langfuse), streaming answers,
   the API container, `/health`, three load tests with a fake LLM (Capacity), several Ollama copies for embedding,
   Prometheus with alert rules mailed by Alertmanager (also when a backup fails), log size limits, daily Redis and
   Qdrant backups with tested restores, also from their copies in object storage, a stuck copy restarting itself,
   deploys one copy at a time, and a production setup that gets its HTTPS certificate by ACME (tested against a local
   stand-in, Pebble). What only a real server would prove is in [infra/README.md](infra/README.md).

## More detail

| Folder | What is in its README |
|---|---|
| [evals/](evals/README.md) | every experiment in the order it ran, the before/after tables, the method and CI |
| [src/ragapp/](src/ragapp/README.md) | the modules, why each pipeline step, indexing and reindexing, the API, invite codes, limits, settings |
| [infra/](infra/README.md) | what docker compose starts, hardening, the reverse proxy, logs, metrics and alerts mailed by Alertmanager, deploys without lost requests, the production setup (HTTPS by ACME), backups and restores with copies in object storage, Langfuse tracing |
| [loadtest/](loadtest/README.md) | the capacity model and the three load tests (today's limits; more slots and 1-4 copies; several Ollama copies) |
| [extension/](extension/README.md) | the Chrome side-panel extension |
| [analysis/](analysis/) | the corpus analysis that the cleaning rules come from |
| [tests/](tests/) | unit tests (no LLM, database or course data needed) |
