# Capacity and load test

The answering LLM runs on a server BUas shares with every student, so the app limits how hard (questions at a time)
and how much (questions a day) it uses it. This page says what those numbers mean for that server, how they were
chosen, and what two load tests measured: the first with today's limits, the second with the limits raised, to see
whether the app itself grows with more API copies ([Load test 2](#load-test-2-does-the-app-grow-with-more-copies)).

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

**Load test** ([loadtest/](.)): N simulated students, each with their own invite code, ask through the proxy as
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
