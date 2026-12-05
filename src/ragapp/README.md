# The application: pipeline, indexing and API

The code in this folder, in more detail than the [main README](../../README.md).

## Modules

```text
src/ragapp/
├── documents.py                          # load the pages file (JSONL, validated); 'Year2' -> 'Year 2'
├── cleaning.py, chunking.py              # corpus cleaning rules; 1,500-character chunks with 200 overlap
├── ingest.py, reindex.py                 # chunk + header + page hash, store; new version and alias switch, --update, --rollback
├── embed.py, bm25.py, colbert.py         # dense vectors (Ollama), BM25 sparse vectors, ColBERT token vectors
├── store.py                              # Qdrant: the collection, storing chunks, the one search query (filter, RRF, ColBERT)
├── student.py, profile.py                # who is asking and when (year, block, week; the Student line); study year per academic year
├── resolver.py, calendar_facts.py        # time and block words -> dates and blocks, in code; facts for the answer prompt
├── calendar.yaml, clock.py               # the academic calendar; today's date in Europe/Amsterdam
├── schedule.py                           # time questions: the block page's week plan, dated by the calendar, as a passage
├── rewrite.py, expansion_cache.py        # follow-up rewrite and query expansion; expansions reused from Redis for 30 days
├── retrieve.py                           # the year/block filter and query vectors; the LangChain retriever
├── neighbours.py                         # the chunks before and after each context chunk, merged into passages
├── generate.py, llm.py, outage.py        # answer prompts; chat models (BUas / Ollama), deadline, retry, circuit breaker
├── rag.py                                # the whole pipeline, step by step
├── api.py, chat.html                     # HTTP API (streaming); the chat page it serves at /
├── invites.py, limits.py, answer_slots.py # invite codes; questions per code and per server; answers at a time
├── capacity.py                           # the LLM capacity (calls a day) -> questions a day and answers at a time
├── profile_store.py, shared_state.py     # saved profiles; REDIS_URL: everything shared by the API copies, in Redis
├── health.py, logs.py, metrics.py        # /health; one JSON log line per request and answer; Prometheus /metrics
├── watchdog.py                           # a copy whose event loop is stuck ends itself, so Docker restarts it
├── backup.py                             # Qdrant snapshots on a schedule; restore into a new version of the index
├── security_headers.py, tracing.py       # CSP and other browser headers; one OpenTelemetry span per pipeline step
└── config.py                             # every switch in one place
```

## The pipeline steps, and why each one is there

The diagram is in the [main README](../../README.md#how-it-works).

| Step | What it does | Why (measured on the dev split) |
|---|---|---|
| Metadata enrichment | Each chunk's metadata is written into its text before embedding ("Year 2 · Block B · page title", a contextual chunk header), so the vector also says where the chunk comes from | Each block has look-alike pages (deadlines, DataLab); right page first 59% → 63% |
| Metadata filtering | The same year/block metadata is stored next to each chunk in Qdrant; search is restricted to the year/block the question names, else the block a "next / last block" points to in the calendar, else the student's own (a question that names several years gets no filter), plus shared pages; template pages are always left out. Year, block and page type have payload indexes, so the filter reads the matching chunks from an index instead of checking every chunk | Right page in top 5 87% → 93% |
| Corpus cleaning | Rules from a corpus-only EDA: merge exact duplicates, drop near-empty pages, keep templates out of search | No retrieval change; fewer junk chunks in the context |
| Query expansion (v2) | The LLM adds synonyms; for a time question that names no year or block, code (not the LLM) puts the student's year, block and week in front of the queries, and removes any year, block or week the LLM added; all queries searched and merged | Within noise alone; with a reranker, student top 5 47% → 73% |
| Hybrid search | BM25 keyword search next to vector search, merged with reciprocal rank fusion | Alone: right page first 64% → 75%, all evidence 57% → 71%, for +0.3 s |
| ColBERT reranker | Late interaction: chunk token vectors computed at indexing time, question scored against them in Qdrant | Most of a cross-encoder's gain at 0.2 s instead of 6-7 s |
| One query | Search, fusion and rerank run as one Qdrant Query API call over one collection: a dense and a BM25 search per query (prefetch), RRF fusion into 30 candidates, ColBERT rescoring them. Before: two searches per query and a rerank call, with the fusion in Python, over three collections | Dev: same context and answer on 51 of 51 questions, same top 10 on 50 (one tie broken the other way at rank 6-7); Qdrant time per question 88 → 11 ms (median) |
| Follow-up rewrite | With earlier turns in the chat, one LLM call first rewrites the latest message into a question that stands alone; search and the answering model see only that question. Without earlier turns there is no extra call | Follow-up templates in the behavioural suite: "And when does it end?" 0 of 7 → 7 of 7 |
| Expansion cache | An expansion already written for the same question, model and prompt is reused from Redis for 30 days ([expansion_cache.py](expansion_cache.py); only while the API runs) | No answer change; saves ~0.8 s and one request to the shared server |
| Neighbour chunks | Each of the 5 chunks the model reads also brings the chunk before and after it on its page, merged into one passage (`NEIGHBOURS=1`) | All answer text in the model's context: 24 → 30 of 45 (dev), 23 → 25 of 39 (test); 1.8x the prompt text, +1.1-1.5 s |
| Calendar facts | Code (no LLM) looks up the dates a question refers to in the academic calendar and gives them to the model, with today's week and the student's block (`CALENDAR_FACTS=1`); the Student line adds the week's row of the block's week plan, read from Qdrant | Week, break, week-dates and next-block-start questions in the behavioural suite: 68 → 117 of 117 |
| Week plan | For a time question ("whats due this week", "lectures tomorrow") from a student whose block is known, code (no LLM) reads the block page's week plan by its structure (week headings, weekday headings, table rows that name a week), dates each entry from the academic calendar, and gives the model the days asked as one passage before the searched ones (`SCHEDULE_PASSAGE=1`, [schedule.py](schedule.py)) | Dev student questions: right behaviour 14 → 18 of 19, correct 5 → 9 and 4 → 8 of 14 (two blind graders), none worse; test: right behaviour 10 → 12 of 14 |

Rejected along the way, with the numbers in the log:
- **Letting the LLM rewrite the search query freely**: page-style top-5 hits fell from 93% to 61%. The 8B model copied
  words from its prompt examples into unrelated queries and dropped key terms.
- **Shortening the reranker's input** to make it faster: it missed answers further down the chunk and lost most of
  its gain.
- **More reranker candidates** (100 instead of 30): no gain; what vector search misses in its top 30 it also misses
  lower down. Keyword search fixed that recall gap instead.

In hindsight, hybrid search should have been the baseline before the reranker was added: it gets about a third of
the reranker's gain at almost no cost.

## Indexing

### Your own documents

The page file format is in the main README ([Running it](../../README.md#running-it)).

Replace the file in one step: write the new one next to it and rename it over the old one (a rename on the same disk
is atomic), never write into the file a reindex may be reading. A file cut off mid-line stops the reindex before it
changes anything (that line is not valid JSON), but one cut exactly at a line end looks like a smaller site, and
`--update` would delete the pages it lacks. (A full reindex keeps the version before it, for `--rollback`.)

### Reindexing

Reindexing never takes search down ([reindex.py](reindex.py)). The app searches one name, a Qdrant
alias (a name that points at a real collection). `python -m ragapp.reindex` builds a new version under a new name,
every chunk with its three vectors in one point, and then points the alias at it, which Qdrant does atomically: a
search sees the old or the new version, never a missing one. The version that was live before stays, and
`python -m ragapp.reindex --rollback` points the alias back at it; older versions are deleted. Indexes in the
layouts before 2026-12 (a plain collection, three collections, chunks without page fingerprints) are not supported
any more: rebuild them with one full reindex.

When only some pages changed, `python -m ragapp.reindex --update` embeds just those, into the live version, and
search stays up. Embedding is the slow part and chunking is quick, so the update
chunks every page and compares each page's fingerprint (`page_hash`, a SHA-256 of its chunks' text and fields,
stored on every chunk) with the one stored on its first chunk; reading those is one point per page, without
vectors. Pages gone from the site are deleted, and the changed and new ones are stored again. A chunk's point id is
a UUID made from its page id and chunk number (`store.point_id`), the same in every build, so a changed chunk
overwrites its old version in place: a page is never missing from search, at most partly old and partly new for a
moment. A page that got shorter loses its chunks past the new end. Each page's first chunk, which holds the
fingerprint, is written after its other chunks, so an update that stops halfway leaves every page finished or still
marked with its old fingerprint, and running it again finishes the job. With 1% of 5 million pages changed, an
update embeds 50,000 pages instead of 5 million. A new embedding model, new chunk settings or a new vector layout
still need a full reindex (a new version); a rollback goes back to the version before the last full reindex,
without the updates since. On this index (2026-12-03): the full reindex took 9.4
minutes for 3,812 chunks; an update right after it compared all 454 pages, found none changed, embedded nothing and
took 1 second.

Backups of the index are Qdrant snapshots of the live version, made by the `qdrant-backup` service every day
([backup.py](backup.py)); `python infra/ops.py restore-qdrant <name>` loads one into a new version and points the
alias at it, so a restore is as safe as a reindex and `--rollback` undoes it. A reindex deletes an old version's
snapshots with the version ([infra/README.md](../../infra/README.md#backups)).

## The API

### Study year, requests and answers

The chat page asks a student's study year once per academic year and keeps it on the server (in Redis), keyed by the student's invite code (its hash, below). The block and week come from today's date and the academic calendar
([calendar.yaml](calendar.yaml)); in the summer or outside the calendar the block is reported as unknown.
Today is the Dutch date (Europe/Amsterdam, [clock.py](clock.py)), not the computer's: the container runs
in UTC, where a question at 00:30 on a Monday in Breda would still get Sunday's week.
`GET /profile` / `PUT /profile` read and save the year, `DELETE /profile` deletes it (the chat page's
"Delete my saved year"; the invite code stays, and so do the question limits' counters until they expire, within a day); `POST /ask` answers 409 until it is known, or takes `year` from
a client without the cookie (the browser extension). Its JSON body also takes `history` (the earlier turns, for
follow-up questions); the server keeps no chat state, the chat page sends the last three turns. `k`, the number of
passages the model reads, is at most 5 (`TOP_K`, the evaluated setting): each passage brings its neighbour chunks, and
more can overflow the local model's 8,192-token window (the measurement is in `config.py`). The reply holds the
answer, its sources (number, title, link, page id and score), where the student is (year, block, week), the question as searched, the step timings and the trace id; the passages the
model read are text from login-protected course pages, so they stay on the server (a response model names the
fields, and FastAPI leaves out the rest).
`POST /ask/stream` takes the same body and streams the answer while the model writes it (one JSON object per line:
the sources, then pieces of the answer, then the full result); the chat page uses it, and if the page is closed the
answer stops at its next piece. The API answers at most `MAX_CONCURRENT_ANSWERS` questions at a time (all its
copies together); more get 503 at once. One student (one invite code) holds at most `STUDENT_CONCURRENT_ANSWERS` (1)
of them: a second question while their first is still answered gets 429 ("The limit is 1 question at a time. You can
ask your next question when the answer to your last one is finished."), so one code can never take every slot and
keep the other students out. The chat page and the extension send one question at a time anyway; only a second tab
or device reaches the limit. The pipeline is blocking code, so each answer holds a thread while it runs, and one copy
may hold every slot: each copy has a thread for every slot (streamed answers in a pool of their own, sync `/ask` in
AnyIO's pool, which has 40 more for the short requests). Python's defaults (asyncio: min(32, CPUs + 4); AnyIO: 40)
would otherwise cap a copy below the slots, with no error, once the slots grow. Embedding the question waits at most 15 seconds (`QUESTION_EMBED_TIMEOUT`;
milliseconds once Ollama holds the model, about 2 s to load it), outside the deadline below, so the longest answer
is the deadline plus that, and the answer slot and the proxy's read timeout last longer. A question has `ANSWER_DEADLINE_SECONDS` for all its LLM calls together (2-3: the follow-up
rewrite, the query expansion, the answer): each call gets only the time that is left, and past it the answer fails
with 503 and frees its slot ([llm.py](llm.py)). A server problem (no connection, timeout, 429, 5xx) is
tried once more within that time, never once part of the answer was streamed; the LLM clients' own retries are off
(the OpenAI SDK's default of 2 retries would give each try the full timeout again). After 3 server problems in a row
the LLM server counts as down: for 30 seconds every question gets 503 at once, before it takes a slot or uses up a
question, and then the server is tried again (a "circuit breaker"). A passed deadline is not a server problem: an
answer still coming but too slow, or a timeout the deadline cut below the full `LLM_TIMEOUT` (120 s), says the
question ran out of time, not that the server is down, so slow but healthy answers never switch the LLM off for
everyone. A server silent for the whole `LLM_TIMEOUT` still counts. `today` and `block` (to try other dates, also `?today=` in the chat page's address) work only
with `TEST_OVERRIDES=1`.

### Invite codes

Invite codes ([invites.py](invites.py)): BUas offers no login the assistant could use, so only a student
with an invite code can use it. Whoever runs the assistant makes one code per student and hands it out:

```
docker compose exec api python -m ragapp.invites create 30      # prints 30 new codes, only now: keep them
docker compose exec api python -m ragapp.invites revoke <code>  # it stops working at once; its saved year is deleted
```

(Outside Docker: `uv run python -m ragapp.invites ...`, with `REDIS_URL` in `.env`.) A student types the code once: the
chat page sends it to `POST /invite-code`, which keeps it in an HttpOnly cookie for 400 days; the extension keeps it in
its storage and sends it as `X-Invite-Code`. A request about a student (`/profile`, `/ask`) without a valid code gets
401, and the page asks for the code. The same code on another device is the same student, with the same limits and
saved year: sharing a code shares one student's questions, it never makes more. "Sign out" on the chat page calls
`POST /sign-out`, which deletes the cookie (the page's script cannot: it is HttpOnly), so on a shared computer the next
person is asked for a code; the extension's Sign out (under ⚙) removes the code from its storage. The code stays
valid, to sign in again on any device, and so does the saved year. A code is 24 random characters
(Crockford's base32, without i, l, o and u, which are easily misread), so 120 bits, and works like an API key. Redis
keeps only each code's SHA-256 hash, which is also the student's id for the limits and the profile: whoever reads
Redis learns no usable code. NIST SP 800-63B (rev. 3, 5.1.2.2, look-up secrets) allows a plain hash for a secret of
at least 112 bits, and asks for a limit on wrong tries only below 64 bits. Guessing one of 1,000 codes at a million
tries a second would take more than 10^19 years, so there is no limit on wrong codes. Checked on the full stack
(2026-12-03): codes made with the command above; without one, `/profile` and `/ask/stream` got 401 over https and
plain http; a right code got an HttpOnly, Secure cookie, typed in capitals with spaces too; Redis held only the
64-character hashes; in the browser the chat page asked for the code, showed the errors for an empty and a wrong one,
and after `revoke` asked for it again with the question kept; "Delete my saved year" kept the code. With the
VPN on, a question asked with a code was answered in 6.6 s (with sources), counted in Redis only under the code's hash
and the server's budget, never under an address.

### Question limits

Question limits ([limits.py](limits.py)): each student (each code) gets a number of questions per minute
and per day, and the whole server one budget per day, so the shared LLM server never gets more than that (2-3 calls
per question). A student's daily limit must stay below the server's budget (the API refuses to start otherwise), so
one code can never use up the day for every other student. No question limit counts the network address: every
question already belongs to a code, and a whole campus behind one address would share it. (The proxy does limit
requests per address, but only to stop floods, sized for a full lecture hall behind one address:
[infra/README.md](../../infra/README.md).) With the defaults, it takes
ten codes at their full day to use up the server's budget (10 x 30 = 300; see [Capacity](../../loadtest/README.md)); the person who handed them out can revoke them. Past a limit the API answers 429 with `Retry-After`, and the chat page shows
which limit and when to ask again ("The limit is 10 questions a minute. You can ask your next question in 40
seconds."), as plain text with the question kept in the box. The wording follows common error-message guidance
(NN/g, GOV.UK, Microsoft): name the limit instead of judging the student, say when it is available again, apologise
only when the whole service is out for the day.

A 503 never uses up a question, so the "try again" it asks for is free. Busy and "LLM server down" refuse before the
question is counted. When the answer fails later because a service did not answer (the deadline passed, the LLM
server failed after its retry, Ollama or Qdrant went down), the question is given back: out of the student's minute
and day and the server's day again. The question is counted first and given back after, rather than counted only once
the answer is done, so that several answers starting at once can never take more than the budget. What stays
counted: a bug (500), a student who leaves the stream (else leaving every answer early would make questions free),
and a copy that crashes mid-answer (nothing is left to give it back). A question given back may still have made LLM
calls (an answer past its deadline did); one answer at a time per code, the deadline and the circuit breaker keep
those bounded.

### Shared state

Shared state ([shared_state.py](shared_state.py)): the invite codes (their hashes), the question limits,
the answer slots, the profiles and the expansion cache are kept in Redis (`REDIS_URL`, required), so that several copies of the API behind a load balancer
count the same questions, share the slots and know the same students. There is one code path: the tests run it
against fakeredis, a Redis in memory, and CI's integration job against a real Redis. Every key but an invite code's expires (a code lasts until it is revoked): a limit's
window when it ends, a slot after the longest answer, a profile 400 days after its last save (as its cookie does). Redis
has a 256 MB cap and refuses writes past it (`noeviction`, so the API answers 503) rather than drop keys. A limit is one Redis key per
window, which Redis deletes when the window ends; one Lua script checks every window and counts the question in all of
them or in none, as one step that no other command can interleave with, so two copies can never both take the last
question. Giving a question back is one more script: it takes one off only the windows the question was counted in
(each window keeps the end time it was created with, so a newer window of the same name is left alone), and only once
per question. An answer slot is a member of a sorted set, scored with the time it runs out
(`ANSWER_DEADLINE_SECONDS` + `QUESTION_EMBED_TIMEOUT` + 30 s): a copy that crashes mid-answer cannot hold its slot forever.
Each student also has a sorted set of their own slots; one script checks and takes both, so two copies can never both
give a student a second slot. Kept per copy on
purpose: the LLM circuit breaker (each copy finds out on its own that the LLM server is down, after at most 3 failed
calls), the `/health` and block-page caches (refreshed within a minute) and the metrics (Prometheus reads every copy).
If Redis does not answer (within 2 seconds), the request gets the same 503 as a down LLM server ("try again in 30
seconds"), and a slot it took goes back. Each copy may open one Redis connection per thread that can send a command at
the same moment (twice the answer slots + 42: the answer threads, AnyIO's threads, `/health`, `/metrics`), never
redis-py's default of 100, which load test 2 hit at 128 answers in one copy (503s with Redis fine).

### Browser protections

Browser protections ([security_headers.py](security_headers.py)): every response says what the browser may
do with it. The chat page's Content-Security-Policy allows only the script and style written in the page, by their
SHA-256 (computed when the API starts), and requests only to its own server: a script that somehow got into the page
would not run. API responses may run nothing (`default-src 'none'`); no other site may frame either
(`frame-ancestors 'none'`, `X-Frame-Options`); `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` and
`Cache-Control: no-store` complete the OWASP REST Security Cheat Sheet's list. The API's own documentation (`/docs`,
`/redoc`, `/openapi.json`) is off unless `API_DOCS=1`. A request body over `MAX_REQUEST_BYTES` gets 413 before the
API reads it (FastAPI's `max_body_size` counts the bytes as they arrive, also without a `Content-Length`): the field
limits only apply once a body is in memory.

### Settings

Settings live in [src/ragapp/config.py](config.py); the main ones can be overridden with environment variables:

| Variable | Default | Options |
|---|---|---|
| `RERANK_CANDIDATES` | `30` | chunks the reranker re-sorts |
| `NEIGHBOURS` | `1` | chunks before/after each context chunk added to its passage; `0`: off |
| `LLM_CALLS_PER_DAY` | `900` | the LLM capacity: calls a day the LLM server takes from the app. The two limits follow from it ([capacity.py](capacity.py), [loadtest/README.md](../../loadtest/README.md)): questions a day for the whole server (a third: 300) and questions answered at a time by all API copies together (enough for the worst burst: 4; more get 503) |
| `STUDENT_CONCURRENT_ANSWERS` | `1` | of those, how many one student (invite code) may hold; one more gets 429 until an answer is done |
| `REDIS_URL` | none | `redis://:password@host:6379/0`: keep limits, answer slots and profiles in that Redis, shared by every API copy (docker compose sets it). Required: the API does not start without it |
| `ANSWER_DEADLINE_SECONDS` | `90` | seconds one question may spend on all its LLM calls together; past it, 503 |
| `TEST_OVERRIDES` | `0` | `1`: the API accepts `today` / `block` from the client (tests, demos) |
| `QDRANT_API_KEY` | none | Qdrant's API key (main README, Running it); unset, no key is sent, for a Qdrant started without one |
| `MAX_REQUEST_BYTES` | `262144` | the largest request body (256 KiB; the largest valid question is ~205 KB); more gets 413 |
| `API_DOCS` | `0` | `1`: serve the API documentation at `/docs` (development; it lists every route and field) |
| `USER_QUESTIONS_PER_MINUTE` / `_PER_DAY` | `10` / `30` | questions per student (per invite code); per day below the server's budget |
| `LLM_BACKEND` | `buas` | `ollama`: answer locally with `qwen3:8b` (no BUas account needed) |
| `LLM_MODEL` | `qwen3.8-27b` | another model the BUas service offers; with `ollama`, default `qwen3:8b` |
| `BUAS_LLM_BASE_URL` / `BUAS_LLM_API_KEY` | none | the BUas LLM service; required with `LLM_BACKEND=buas` (the API does not start without them) |
| `CALENDAR_FACTS` | `1` | `0`: no calendar facts in the answer prompt |
| `SCHEDULE_PASSAGE` | `1` | `0`: no week-plan passage for time questions |
| `EMBED_QUESTIONS_PER_MINUTE` | `580` | the embedding capacity: questions a minute all Ollama copies together embed, measured ([loadtest/README.md](../../loadtest/README.md), "Load test 3"); the answer slots never exceed what it keeps up with. Measure again on another computer or with other copies |
| `EMBED_THREADS` | `0` | CPU threads for each embedding (`0`: Ollama's choice); docker compose sets `4` a copy, so that copies x threads stay within the CPU's cores |
| `QDRANT_URL` | `http://127.0.0.1:6333` | the Qdrant to search (compose sets its own) |
| `COLLECTION` | `adsai_chunks_clean` | the alias the app searches; a reindex points it at a new version |
| `TRACING` / `TRACE_CONTENT` | `0` / `0` | `1`: send traces to Langfuse ([infra/](../../infra/README.md#tracing-optional-every-step-of-every-question-in-langfuse)); `1`: also record questions and answers |

The BUas backend reads `BUAS_LLM_BASE_URL` and `BUAS_LLM_API_KEY` from a git-ignored `.env` file in the project
folder (the BUas service needs the campus network or VPN). Embeddings and the eval judge stay local either way.
