# Capacity and load test

The answering LLM runs on a server BUas shares with every student, so the app limits how hard (questions at a time)
and how much (questions a day) it uses it. This page says what those numbers mean for that server, how they were
chosen, and what three load tests measured: the first with today's limits, the second with the limits raised, to see
whether the app itself grows with more API copies ([Load test 2](#load-test-2-does-the-app-grow-with-more-copies)),
and the third with several Ollama copies sharing the embedding
([Load test 3](#load-test-3-several-ollama-copies-and-the-embedding-cap)).

**One setting: the LLM capacity.** Both limits follow from one number, `LLM_CALLS_PER_DAY` (default 900): the calls a
day the LLM server takes from this app ([capacity.py](../src/ragapp/capacity.py)). In plain words:

1. A question makes at most 3 calls, so the app answers 900 / 3 = **300 questions a day**. Even if every question is
   a follow-up, the budget never sends more calls than the capacity.
2. The worst burst that budget allows is the whole day's questions within 30 minutes: 10 questions a minute. The app
   gets the **fewest answer slots** that turn away at most 2% of the questions in that burst: 4. Fewer, and students
   get "busy" in a burst; more, and the app asks more of the server at once than its budget can ever use.

A server that takes ten times as much (9,000 calls) gives 3,000 questions a day and 18 slots, not 40: many questions
at once even out, so the slots grow slower than the budget. Change the one number; the two limits cannot disagree.

**One question** is 2 calls to the LLM server, 3 for a follow-up (rewrite, expansion, answer; one after another). Timed
on the BUas server (`qwen3.8-27b`, 5 answers: 4 Langfuse traces and the full-stack check): the expansion reads ~210
tokens, writes ~15, in 0.7-0.9 s; the answer reads 1,500-2,200 tokens, writes 30-70, in 1.2-4.4 s. With the slowest of
those, a whole answer holds its slot for ~6.5 s: ~5.3 s of LLM and ~1 s of our own work (embedding, search, rerank).

**A repeated question is 1 call** (2 for a follow-up): the expansion comes from a cache
([expansion_cache.py](../src/ragapp/expansion_cache.py)). The expansion depends only on the question, the model and the
prompt, so those make the cache key: the question with case and extra spaces ignored, hashed together with
`LLM_MODEL` and the expansion prompt (a new model or prompt simply starts new entries; Redis holds no question text in
its key names). The year/block the student studies in are not in the key: the expansion never sees them, they are added
to the search afterwards. Each entry lasts 30 days, in the same Redis as the limits, shared by every API copy. Repeats
take the same question slot and daily budget as any question (the limits count questions, not calls); what the cache
saves is ~0.8 s and one request to the shared server. The cache never fails an answer: if Redis does not answer
there, the expansion is asked from the LLM as before (a Redis that is down already stops questions earlier, at the
limit check). It is on only while the API runs: evals and scripts run without Redis and always ask the LLM. Size: an
entry is a few hundred bytes, so even 300 new questions a day for 30 days (~9,000 entries) is a few MB of Redis's
256 MB cap (`noeviction`: nothing is dropped early to make room).

**`MAX_CONCURRENT_ANSWERS` = 4: how hard.** A question's calls run one after another, so 4 answer slots mean at most 4
requests open at the BUas server at any moment, however many students or API copies (the load test checks this). One
invite code holds at most one of them (`STUDENT_CONCURRENT_ANSWERS` = 1), so at least 4 students are served at once. The
most the app answers is 4 slots / 6.5 s ≈ 37 questions a minute (measured: 40). With no queue, a question that finds
every slot taken is refused at once ("unavailable, try again in a few seconds"); how often that happens, for
questions arriving at random, is the Erlang B formula (the textbook model of a system that turns away what it cannot
serve at once):

| questions a minute | 2 slots | 4 slots | 6 slots |
|---|---|---|---|
| 5 | 8.7% | 0.2% | 0.0% |
| 10 | 22.0% | 2.0% | 0.1% |
| 20 | 42.6% | 11.3% | 1.7% |

4 is the fewest slots that turn away at most 2% at 10 questions a minute (capacity.py works it out the same way).
That rate is a peak: at it, the whole daily budget below is gone in 30 minutes. A busy evening (half of 300 questions in two hours) is ~1.3 a minute. More slots
would ask more of the shared server at once for no gain a student would notice. So there is no waiting line either:
it would only help at rates the daily budget cannot keep up anyway.

**`SERVER_QUESTIONS_PER_DAY` = 300: how much.** 600-900 calls and ~0.75 million tokens read a day, at most. BUas
publishes no limit; the only data point is that a lecturer's server disabled an account after ~900 calls in a day and
a half (~600 a day), so 300 is a ceiling at that level, not a target. Lower `LLM_CALLS_PER_DAY` if BUas names a
limit.

**`USER_QUESTIONS_PER_DAY` = 30 per invite code.** One long study session (a question a minute for half an hour).
The server's budget holds ten such days (300 / 30), which suits about 30 codes: overbooked like airline seats, because
not every student asks every day. On a day when more than ten students use their whole day, the budget runs out and
the rest are told when it is available again; a guaranteed share would be 300 / 30 = 10 questions each, too few for
one session. With 100 a code (before), three codes could use up the day for everyone.

**Load test 1** ([loadtest/](.)): N simulated students, each with their own invite code, ask through the proxy as
fast as they can (the next question as soon as the answer is done; after a 503 they wait its `Retry-After`), 60 s per
level, on a throwaway copy of the docker compose stack with the live index. The LLM is a fake
([fake_llm.py](fake_llm.py)): it waits as long as the slowest BUas traces and sends dummy text, so the test
made no BUas calls. Results ([evals/results/loadtest_summary.json](../evals/results/loadtest_summary.json)):

| students | questions | answered | refused (503) | answers a minute | answer p50 / p95 | first word p50 / p95 | LLM calls at once |
|---|---|---|---|---|---|---|---|
| 1 | 10 | 10 | 0 | 10 | 6.4 / 7.6 s | 2.0 / 3.2 s | 1 |
| 2 | 20 | 20 | 0 | 20 | 6.4 / 6.4 s | 2.0 / 2.0 s | 2 |
| 4 | 40 | 40 | 0 | 40 | 6.4 / 6.5 s | 2.0 / 2.1 s | 4 |
| 8 | 88 | 40 | 48 | 40 | 6.1 / 6.5 s | 1.7 / 2.1 s | 4 |
| 16 | 184 | 40 | 144 | 40 | 6.1 / 6.6 s | 1.7 / 2.1 s | 4 |

- An answered question is as fast with 16 students as with 2 (p95 6.4-6.6 s): our own side (embedding, search,
  rerank on CPU) does not slow down at 4 at a time. The 1-student p95 (7.6 s, 10 questions) is one slow first
  question, most likely the embedding model loading again: the run started after more than 5 minutes without a
  question, and Ollama unloads an unused model after 5 minutes.
- The cap holds: never more than 4 calls at the LLM server. Past 4 students the extra questions are refused at once
  (503, in milliseconds), not answered slower.
- In a first run, one question at 8 students got 502 from the proxy ("upstream prematurely closed connection"):
  nginx reused an idle connection to an API copy just as uvicorn closed it (uvicorn closes idle connections after
  5 s, nginx kept them 60 s). Fixed: nginx now gives them up after 4 s; the table is the run after the fix, with no
  502. The race is milliseconds wide: ~150 requests timed to hit it did not, so the rerun alone proves little.

Not shown: how the BUas server itself slows down when it is busy (the fake always takes the same time), and its other
users. Rerun: start the fake (`uv run uvicorn fake_llm:app --app-dir loadtest --port 8099`), point a copy of the
stack's `BUAS_LLM_BASE_URL` at `http://host.docker.internal:8099/v1`, make a code per student, then
`uv run python loadtest/students.py --help`.

The table above was measured before the proxy had rate limits ([infra/README.md](../infra/README.md)). All simulated
students come from one address, so a rerun through the proxy now also meets its per-address limits on `/ask*` (10 a
second, burst 50) and on requests in progress (100), and `students.py` waits for `Retry-After` only after a 503, not
after the proxy's 429. To measure the app rather than the proxy, point the load test at the API copies directly, or
raise those two limits in the throwaway copy's `nginx.conf`.

## Load test 2: does the app grow with more copies?

Load test 1 measured today's limits: 4 slots, so at most ~40 answers a minute however many copies. It could not show
whether the app itself would answer more if the LLM server allowed it. Load test 2 raises the LLM capacity and adds
copies, with the LLM's time still fixed by the fake. Results:
[loadtest2_summary.json](../evals/results/loadtest2_summary.json) (32 slots),
[loadtest2_many_slots_summary.json](../evals/results/loadtest2_many_slots_summary.json) (129 slots) and
[loadtest2_ollama_parallel4_summary.json](../evals/results/loadtest2_ollama_parallel4_summary.json).

**How.** [scaling.py](scaling.py) runs the compose stack as a project of its own ([compose.yml](compose.yml): other
ports and subnet, so a running stack is not touched; the fake LLM on compose's network; never the project's `.env`).
`LLM_CALLS_PER_DAY` = 19,500 gives 6,500 questions a day and **32 answer slots**. For 1, 2 and 4 API copies, 8 to 48
students ask for 60 s each, as fast as they can, split evenly over the copies' own ports (not through the proxy and
its per-address limits). Every question is new (a number and a random tag are added), so no expansion comes from
the cache and each makes 2 LLM calls (0.93 s + 4.37 s in the fake). The per-student limits are raised so they are
not what is measured. Per level: the students' numbers, each copy's step times from its `/metrics`, and each
container's CPU from `docker stats` (100% = one core). This computer: 8 cores (16 threads), Docker Desktop on
Windows; the embedding model runs on the CPU in compose's Ollama, as in the real stack.

| copies | students | answers a minute | refused (503) | answer p50 / p95 | first word p95 | retrieve (mean) | CPU: API copies / Ollama / Qdrant |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 88 | 0 | 5.5 / 6.1 s | 2.2 s | 0.21 s | 84% / 141% / 2% |
| 1 | 16 | 176 | 0 | 5.6 / 6.4 s | 2.5 s | 0.28 s | 166% / 258% / 3% |
| 1 | 32 | 346 | 0 | 5.6 / 7.2 s | 3.4 s | 0.39 s | 321% / 501% / 6% |
| 1 | 48 | 337 | 177 | 5.7 / 7.8 s | 3.9 s | 0.51 s | 371% / 554% / 6% |
| 2 | 8 | 88 | 0 | 5.6 / 6.3 s | 2.5 s | 0.28 s | 120% / 189% / 3% |
| 2 | 16 | 155 | 0 | 5.8 / 10.3 s | 6.4 s | 1.03 s | 286% / 536% / 5% |
| 2 | 32 | 309 | 0 | 6.3 / 8.4 s | 4.6 s | 1.13 s | 423% / 597% / 7% |
| 2 | 48 | 299 | 178 | 6.5 / 8.3 s | 4.5 s | 1.27 s | 418% / 604% / 7% |
| 4 | 8 | 88 | 0 | 5.6 / 6.2 s | 2.4 s | 0.34 s | 134% / 213% / 3% |
| 4 | 16 | 174 | 0 | 5.7 / 6.7 s | 2.8 s | 0.38 s | 256% / 405% / 4% |
| 4 | 32 | 285 | 0 | 7.0 / 8.5 s | 4.7 s | 1.63 s | 403% / 577% / 6% |
| 4 | 48 | 285 | 179 | 7.1 / 9.3 s | 5.4 s | 1.73 s | 412% / 619% / 6% |

**What it shows.**

- **Answers a minute do not grow with copies.** One copy already answers all 32 slots' worth: 346 a minute at 32
  students, none refused, which is the slots' own ceiling (32 answers / ~5.6 s each = ~343 a minute). Two and four
  copies answered 309 and 285. That difference is not a clear loss: the same setup (1 copy, 32 students) gave 276 in
  another run the same day (the next table). The fair reading is flat: more copies add nothing here.
- **The slots decide, as designed.** At 48 students a third of the questions (177-179) are refused at once with 503,
  with 1, 2 or 4 copies alike, and the fake never had more than 32 calls open. How many are answered at once is set
  by the LLM capacity, not by the number of copies.
- **One copy is not the limit.** The threads are sized from the slots now ([src/ragapp/README.md](../src/ragapp/README.md)):
  with 129 slots (below), one copy had 122 LLM calls open at once (one per answer) and answered 402 a minute on ~4 cores. Qdrant (6-7%
  CPU) and Redis (1%) are far from any limit.
- **What limits it next: embedding the question.** Every copy embeds through the one Ollama, on the CPU, one request
  at a time with 8 threads (its log: `n_seq_max = 1`): about 0.9 CPU-seconds per answer (one call with the 2-3 search queries, through a
  0.6B-parameter model), against ~0.6 for the API itself. Ollama stays near 600% CPU however many copies send to it,
  so the copies only add waiting there: the retrieve step (embedding + search) grows from 0.2 s to 1-1.7 s at 32
  answers at once. More copies also use more of the same 8 cores (API ~320% -> ~410%), which leaves less for Ollama;
  that is a likely reason for the slightly slower answers with 2 and 4 copies, but it was not measured on its own.

**Past the LLM's limit.** To find the app's own ceiling, the capacity was raised to 96,000 calls a day: 32,000
questions, 129 slots. Answers a minute:

| copies | 32 students | 64 | 96 | 128 |
|---|---|---|---|---|
| 1 | 276 | 337 | 378 (24 failed) | 402 (76 failed, 6 refused) |
| 2 | 325 | 371 | 402 (5 failed) | 348 (166 failed) |
| 4 | 324 | 359 | 388 (6 failed) | 310 (212 failed) |

The curve flattens at **~400 answers a minute on this computer, with any number of copies**: the questions queue at
Ollama (retrieve 6-13 s), and from ~96 at once some wait longer than the 15 s embedding timeout
(`QUESTION_EMBED_TIMEOUT`) and fail with 503 "try again" (the question is given back). Raising `OLLAMA_NUM_PARALLEL`
to 4 ([loadtest2_ollama_parallel4_summary.json](../evals/results/loadtest2_ollama_parallel4_summary.json)) changed
nothing: Ollama read the setting but still ran the model one request at a time (`n_seq_max = 1`). Found later, in its
source (`server/sched.go`, v0.40.19): every model that cannot write text is loaded with one request at a time,
whatever the setting says ([Load test 3](#load-test-3-several-ollama-copies-and-the-embedding-cap)).

The 6 refusals at 1 copy x 128 were a second hidden cap of one copy, not the slots: redis-py's connection pool allows
100 connections by default, and past that every command failed at once (`MaxConnectionsError`, a 503 with Redis
fine). The pool is now sized from the threads ([src/ragapp/README.md](../src/ragapp/README.md), "Shared state"); the
`OLLAMA_NUM_PARALLEL` run, at 1 copy x 128 students again, had none.

**In short.** With today's LLM capacity (4 slots, ~37 answers a minute), the app on one computer has about ten times
that in reserve before its own work becomes the limit. The LLM server sets the number of answers; copies add failover
and one-at-a-time deploys ([infra/README.md](../infra/README.md)), not answers, as long as they share one computer
and one embedding service. Growing past ~400 a minute needs the embedding to grow with the copies (an embedding
service per copy or on a GPU) or copies on more machines. None of that is built here.

Two things the runs met, and how they were handled. A student who waits exactly the 5 s of `Retry-After` can send
the next question on a connection that uvicorn closes after 5 s idle; in a first run that gave "server disconnected"
and stopped the test. So the simulated students now wait up to a second more, as a person does, and a dropped
connection is counted as an outcome instead of ending the run. And once, a copy's very first seconds gave one Qdrant
read error (1 of 89 answers at 2 copies x 8 students, in a run before the table); it did not happen again.

Not shown: the real BUas server under load (the fake always takes the same time), and a second machine.

**Rerun** (from the repository folder; nothing here reaches the BUas server or a running stack):

1. A throwaway env file, e.g. `lt.env`: `QDRANT_API_KEY` and `REDIS_PASSWORD` (any random values), `MODELS_DIR`
   (the folder with the reranker and BM25 model files, e.g. the main checkout's `models`), and optionally
   `LLM_CALLS_PER_DAY` (default 19500: 32 slots), and `EMBEDDERS`, `EMBED_THREADS`, `EMBED_QUESTIONS_PER_MINUTE`
   (Load test 3). Next to another load test: `COMPOSE_PROJECT_NAME` in the environment, `LOADTEST_NET` in the file.
2. The index and the embedding model, copied from the running stack's volumes into the test project's (no download):

   ```
   docker volume create ragapp-loadtest_qdrant_data
   docker volume create ragapp-loadtest_ollama_data
   docker run --rm -v rag_qdrant_data:/from:ro -v ragapp-loadtest_qdrant_data:/to -v rag_ollama_data:/ofrom:ro -v ragapp-loadtest_ollama_data:/oto --entrypoint sh qdrant/qdrant:v1.20.2 -c "cp -a /from/. /to/ && cp -a /ofrom/. /oto/"
   ```

3. The API image: `docker compose -f docker-compose.yml -f loadtest/compose.yml --env-file lt.env build api`, or tag
   an API image built before as `ragapp-loadtest-api` (the test mounts `src/` over the image's code).
4. Start it, and make one invite code per student:
   `docker compose -f docker-compose.yml -f loadtest/compose.yml --env-file lt.env up -d --no-build api`, then
   `docker compose -p ragapp-loadtest exec api python -m ragapp.invites create 128 > codes.txt`.
5. `uv run python loadtest/scaling.py --env-file lt.env --codes codes.txt --questions questions.jsonl --copies 1,2,4
   --users 8,16,32,48 --out evals/results/loadtest2_summary.json` (about 15 minutes; questions: one per line, or
   JSON lines with a "question" field).
6. Remove it all: `docker compose -p ragapp-loadtest down -v`.

## Load test 3: several Ollama copies and the embedding cap

Load test 2 ended at embedding: one Ollama, one question at a time. Ollama does that for every embedding model
whatever `OLLAMA_NUM_PARALLEL` says (its scheduler sets 1 for models that cannot write text), so more questions at
once need more Ollama copies. `docker-compose.yml` now runs `EMBEDDERS` copies (default 2) of the same image and model
build behind a small nginx (`embedder`, [infra/embedder/nginx.conf](../infra/embedder/nginx.conf)) that gives each
question to the copy with the fewest open, and each copy gets `EMBED_THREADS` CPU threads (default 4; Ollama takes the
number only with a request, so the API sends it, [embed.py](../src/ragapp/embed.py)).

**First, the embedder alone** ([embed_bench.py](embed_bench.py): 95 golden-set questions with the fake's expansion,
32 at once, 20 s each; this computer: 8 cores, 16 threads):

| Ollama copies x threads | questions a second |
|---|---|
| 1 x 8 (its own choice; before) | 15.8-16.5 |
| 1 x 4 | 11.5 |
| 2 x 8 | 11-13 |
| 2 x 4 (the new default) | 16.3 |
| 4 x 8 | 0.6 |
| 4 x 4 | 18.2 |
| 4 x 2 | 20.0 |

Every setup gave exactly the vectors of the first (largest difference 0.0 over 20 questions), so the index still
matches. **The CPU is the limit:** with about 8 threads in all, copies change little (16 -> 20 at most); with more
threads than cores the copies wait for each other, and 4 x 8 nearly stops. So the default keeps the 8 threads one
Ollama took, in 2 copies: the same speed alone, and one copy can restart while the other embeds.

**Then the whole app** ([scaling.py](scaling.py), fake LLM, 96,000 calls a day = 129 slots, so the LLM is not the
limit; 45 s a level). Before: 1 Ollama, its own threads
([loadtest3_before_summary.json](../evals/results/loadtest3_before_summary.json)). After: 2 x 4
([loadtest3_2x4_summary.json](../evals/results/loadtest3_2x4_summary.json)). Answers a minute (failed at the 15 s
embedding timeout), retrieve mean:

| API copies | students | before | after (2 x 4) |
|---|---|---|---|
| 1 | 64 | 431, retrieve 4.3 s | 528, retrieve 2.3 s |
| 1 | 128 | 532, retrieve 11.6 s | 623, retrieve 8.7 s |
| 2 | 64 | 455, retrieve 3.9 s | 472, retrieve 3.4 s |
| 2 | 128 | 517 (29 failed), retrieve 11.0 s | 580 (5 failed), retrieve 10.0 s |
| 4 | 128 | 516 (27 failed) | not run (stopped) |

About 12-17% more answers a minute at 128 students, and far fewer that fail at the embedding timeout. At 32 students
both answer all (~340 a minute, the slots' own pace). This run's "before" is higher than load test 2's (~400): other
questions (the golden sets, not load test 2's) and 45 s levels. Compare within one run only.

**The cap.** The answer slots are now the fewer of what the LLM capacity needs and what the embedding keeps up with
([capacity.py](../src/ragapp/capacity.py)): `EMBED_QUESTIONS_PER_MINUTE` / 60 x 6.5 s. Past that, one slot more adds
no answer, only a question waiting at the embedder, and with that many slots the longest wait there is 6.5 s, below
the 15 s timeout. Its default, 580, is the "after" figure at the default 2 API copies: 62 slots, far above today's 4,
which the LLM capacity sets. A run with the cap on (expected: the same answers a minute at 128 students, none failed)
was not done; the bound itself is tested in [tests/test_capacity.py](../tests/test_capacity.py).

**What only more machines would show.** On one computer the API copies and the Ollama copies share the same cores,
so neither more API copies nor more Ollama copies add much: here at most ~620 answers a minute. Ollama copies on their
own machines would each add about 16-20 questions a second, if the balancer reaches them (the `embedder` would list
their addresses instead of one compose service), and `EMBED_QUESTIONS_PER_MINUTE` must then be measured again. Not
tested here: there is one machine.
