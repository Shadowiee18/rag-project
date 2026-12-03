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

Development split. The starting point is plain vector search over the cleaned index; the default is the current
pipeline.

| | Page-style questions (28) | | Student-style questions (15) | |
|---|---|---|---|---|
| | start | **default** | start | **default** |
| Right page ranked first | 64% | **86%** | 33% | **47%** |
| Right page in the top 5 | 89% | **100%** | 47% | **67%** |
| All answer evidence in the LLM's context | 57% | **71%** | 20% | **27%** |
| Median time per answer | 3.5 s | **3.7 s** | 3.4 s | **3.6 s** |

Held-out test split, run once at the end of Phase 2. The starting point is the same configuration, taken from an
early run that covered every question:

| | Page-style questions (26) | | Student-style questions (13) | |
|---|---|---|---|---|
| | start | **default** | start | **default** |
| Right page ranked first | 77% | **77%** | 23% | **46%** |
| Right page in the top 5 | 96% | **96%** | 54% | **69%** |
| All answer evidence in the LLM's context | 65% | **73%** | 15% | **31%** |
| Median time per answer | 4.0 s | **4.1 s** | 2.9 s | **4.8 s** |

The test split is more modest than the development split. On page-style questions the page-level gain did not carry
over: the starting point was already high there, and the improvement is only in the chunks the LLM sees (+2
questions). Student-style questions improve on every retrieval measure, by 2-3 questions out of 13. The development
gain on page-style questions (+6 questions ranked first) was partly a result of choosing the configuration on that
same split, among many runs on 28 questions.

**Answering model (Phase 3).** The same retrieval, with the local `qwen3:8b` or `qwen3.8-27b` on the BUas LLM service
writing the answer; all 51 development answers graded blind by Claude with the rubric:

| Development split (51) | `qwen3:8b`, local | **`qwen3.8-27b`, BUas (default)** |
|---|---|---|
| Correct | 31 | **33** |
| Faithful: every claim in its sources | 37 | **48** (12 better, 1 worse: McNemar p = 0.003) |
| Wrong dates/weeks in the 117-case behavioural suite | 28 | **5** |

The larger model is not right more often, but it makes things up far less: it says "I don't know" instead of guessing.

**Neighbour chunks (Phase 4).** The same pages are found; each of the 5 chunks the model reads also brings the chunk
before and after it on its page, merged into one passage (`NEIGHBOURS=1`, default). Answers graded blind by Claude:

| | Development (45 / 51) | Test (39 / 44, run once) |
|---|---|---|
| All answer text in the model's context | 24 -> 30 of 45 (6 gained, 0 lost) | 23 -> 25 of 39 (2 gained, 0 lost) |
| Right answers among the changed ones | 7 gained, 0 lost (p = 0.016) | 3 gained, 2 lost |
| Answers with unsupported claims | 3 -> 4 | 2 -> 1 |
| Cost | 1.8x the prompt text, +1.1-1.5 s per answer | |

**Block search (Phase 4).** A question with a year/block scope (the student's own block, a named block, "next
block") also gets the same searches over that block's own pages, without the shared pages, so the block's pages are
candidates even when shared pages fill the first results; the reranker decides the order.
Right page in the top 5 (retrieval only):

| | Development | Test (run once) |
|---|---|---|
| Student questions | 11 -> 14 of 17 | 9 -> 12 of 13 |
| "What do we have next / did we do last block?" (templates) | 4 -> 18 of 18 | 4 -> 18 of 18 |
| Shared-page answers asked with a block in front | 22 -> 22 of 24 | 20 -> 19 of 21 |
| Page-style questions | 28 -> 28 of 28 | 25 -> 25 of 26 |

An LLM label deciding per question whether to add the search found the same student pages and was dropped: one
mechanism, no extra LLM call.

Answers (Phase 5, dev, against a same-day run with it off; the 13 changed answers graded blind): it fixes the
schedule questions it targets ("whats due this week", "whats happening next week", "when is the next lecture") but
the block's own pages also push useful shared pages out of the context, so three other answers get worse: right
answers 4 -> 5, wrong 5 -> 4 among the changed ones. Below its rule (at least 3 more right answers): **not adopted**;
its code is at the tag `archive/course-map-block-search`.

**Follow-up questions (Phase 6).** "And when does it end?" means nothing to the search on its own. With earlier
turns in the chat, one LLM call first rewrites the latest message into a question that stands alone ("When does the
next block end?"); search and the answering model then see only that question. Without history there is no extra
call, so single questions take the same path as before. Measured on follow-up templates in the behavioural suite
(each after a written first turn, gold from the calendar):

| | Follow-up asked alone | With the earlier turn |
|---|---|---|
| "And when does it end?" after "When does the next block start?" | 0 of 7 (all 7 give the current block's end) | **7 of 7** |
| "What will we study in it?": next block's page found first | 0 of 7 | 0 of 7 |
| A new, complete question after an unrelated turn | | 10 of 10 (the rewrite leaves it unchanged) |

The rewrite was right in all 24 follow-ups. The "study in it" cases still fail because the search for "the next
block" does not find that block's pages (the known next-block weakness below); with the earlier turn the model now
says "I don't know" there instead of describing the current week. A first version of the check ("And week 9?" after
the dates of week 2) passed 10 of 10 even without the earlier turn, because the question names its week; it was
replaced.

**Checking the evaluation itself (Phase 4).** No pipeline change; the measuring was checked before measuring more
(details in `evals/README.md`, "Phase 4"):

| | Before | After |
|---|---|---|
| Student question labels | written once, 31 of 33 approved in bulk | relabelled by two blind labellers: 33 / 33 agree; 4 now "clarify", 3 "don't know", 8 answer pages changed |
| Same setup run 3 times on dev | swung between 4 and 6 right answers | identical answers, word for word: the pipeline is deterministic, the swing was the grading |
| Two graders on the same answers | kappa 0.33-0.57 (local 8B judge vs Claude, old labels) | 41 / 42 same correctness (kappa 0.92 on student questions), 51 / 51 same behaviour verdict |
| Scoring bugs fixed | `n/a` answers counted as wrong; good "I don't know" scored 0; good declines scored as missing "I don't know" | |

Baseline on the checked development set (today's default): student questions 5 of 14 answerable right, 9 of 19 with
the right behaviour, and the largest group of failures is 4 over-refusals ("I don't know" to a question the site
answers); page questions 27 of 28 right, 31 of 32 with the right behaviour. Labellers and graders are Claude; two of
the same model agreeing shows consistency, not that the labels are right.

- **Page-style** questions are written from the pages and use their vocabulary. **Student-style** questions come from
  a real student and are short, vague and date-dependent ("vpn?", "whats due this week"). They are much harder.
- The best configuration measured (hybrid search + cross-encoder reranker) reaches 96% / 100% / 86% on page-style
  questions, but takes 9.5 s per answer on this hardware. The default gives up 3-4 page-style questions to answer in
  under 5 s.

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

| Step | What it does | Why (measured on the dev split) |
|---|---|---|
| Metadata enrichment | Each chunk's metadata is written into its text before embedding ("Year 2 · Block B · page title", a contextual chunk header), so the vector also says where the chunk comes from | Each block has look-alike pages (deadlines, DataLab); right page first 59% → 63% |
| Metadata filtering | The same year/block metadata is stored next to each chunk in Qdrant; search is restricted to the year/block the question names, else the student's own, plus shared pages. Year, block and page type have payload indexes, so the filter reads the matching chunks from an index instead of checking every chunk | Right page in top 5 87% → 93% |
| Corpus cleaning | Rules from a corpus-only EDA: merge exact duplicates, drop near-empty pages, keep templates out of search | No retrieval change; fewer junk chunks in the context |
| Query expansion (v2) | The LLM adds synonyms; code (not the LLM) adds the student's current week to time questions; all queries searched and merged | Within noise alone; with a reranker, student top 5 47% → 73% |
| Hybrid search | BM25 keyword search next to vector search, merged with reciprocal rank fusion | Alone: right page first 64% → 75%, all evidence 57% → 71%, for +0.3 s |
| ColBERT reranker | Late interaction: chunk token vectors computed at indexing time, question scored against them in Qdrant | Most of a cross-encoder's gain at 0.2 s instead of 6-7 s |
| One query | Search, fusion and rerank run as one Qdrant Query API call over one collection: a dense and a BM25 search per query (prefetch), RRF fusion into 30 candidates, ColBERT rescoring them. Before: two searches per query and a rerank call, with the fusion in Python, over three collections | Dev: same context and answer on 51 of 51 questions, same top 10 on 50 (one tie broken the other way at rank 6-7); Qdrant time per question 88 → 11 ms (median) |

Rejected along the way, with the numbers in the log:
- **Letting the LLM rewrite the search query freely**: page-style top-5 hits fell from 93% to 61%. The 8B model copied
  words from its prompt examples into unrelated queries and dropped key terms.
- **Shortening the reranker's input** to make it faster: it missed answers further down the chunk and lost most of
  its gain.
- **More reranker candidates** (100 instead of 30): no gain; what vector search misses in its top 30 it also misses
  lower down. Keyword search fixed that recall gap instead.

In hindsight, hybrid search should have been the baseline before the reranker was added: it gets about a third of
the reranker's gain at almost no cost.

## Evaluation

- **Two question sets**: 62 page-style and 33 student-style questions, each with an expected answer, the pages that
  hold it, and short exact phrases from the answer. Unanswerable questions are included, and the expected answer is
  "I don't know".
- **Development / test split**: 50/50 per question type with a fixed seed. Failures are inspected on the development
  split only; the test split is run once, at the end of a phase, and reported as totals.
- **Retrieval metrics**: hit@k and MRR on pages, plus **chunk-level evidence**: whether the exact answer phrases are
  in the chunks the LLM actually saw. Page-level hit@5 was 93% while only 61% of questions had all their evidence in
  the context, so the page metric was hiding a chunk problem.
- **Answer metrics**: a local LLM judge grades correct / partial / wrong against the expected answer. A stronger model
  graded the same answers blind with a written rubric: 76% the same label (Cohen's kappa 0.57). Correctness numbers
  are treated as rough; retrieval numbers are exact. From Phase 3 on, Claude is the only judge (blind, rubric v1.2,
  `evals/score.py`): the answering model may now be larger than the local 8B judge, and a judge weaker than the model
  it grades is not trusted. The local judge was removed later; its code is in git history (commit 7025176).
- **Results per group**: every question is labelled with a question type (schedule, deadline, overview, rules, how-to,
  concept, people, out of scope; labelled by an LLM, not reviewed by a person) and a segment (the year/block its answer lives in, computed from the source pages), and
  development runs report each group separately. An average over everything hides where the system fails.
- **Noise floor**: one question is 3.6 points (page) or 6.7 points (student) on the development split. A difference is
  called real only when it spans several questions.
- **The eval was reviewed too**: a review found three bugs in the eval code (judge label parsing, partial refusals,
  and the app and eval merging result lists of different depth). Each got a failing test, a fix, and all 52 saved
  runs were re-graded from their saved answers.
- **Behavioural suite** (`evals/behavioral.py`): 135 template questions asked as a student of every year and block, on
  week 1, week 3, the last week and every break ("which week are we in?", "dates of week N", "when does the next block
  start?", "what do we have next block?", and two wordings of the same question), plus 24 follow-ups asked after a
  written first turn. Gold answers come from the official calendar, scoring is exact match in code: no judge, no hand
  labels.
- **Paired comparisons with intervals** (`evals/compare.py`): two runs compared question by question, with 95%
  intervals and McNemar's exact test, so a one-question difference is reported as noise. **Behaviour grading**
  (rubric v1.3): whether an answer answered, asked back, said it didn't know or declined, and whether that was right,
  with a CRAG-style score (right +1, abstained 0, wrong -1).
- **CI**: Ruff's error checks (unused imports, undefined names) and 880+ unit tests on every pull request. They need no LLM, database or course data: the models are faked, Qdrant runs in memory and Redis is a fake. An integration job then runs the Qdrant and Redis tests (search, reindex and update, limits, answer slots, profiles) again on real servers, the same versions docker compose runs, started by GitHub Actions for the job (`services:`); locally the same with `TEST_QDRANT_URL` / `TEST_REDIS_URL` ([tests/conftest.py](tests/conftest.py)). The API's Docker image is built too, and its code imported inside it as the non-root user (never pushed).

## Capacity

The answering LLM runs on a server BUas shares with every student, so the app limits how hard (questions at a time)
and how much (questions a day) it uses it. This section says what those numbers mean for that server, how they were
chosen, and what a load test measured.

**One question** is 2 calls to the LLM server, 3 for a follow-up (rewrite, expansion, answer; one after another). Timed
on the BUas server (`qwen3.8-27b`, 5 answers: 4 Langfuse traces and the full-stack check): the expansion reads ~210
tokens, writes ~15, in 0.7-0.9 s; the answer reads 1,500-2,200 tokens, writes 30-70, in 1.2-4.4 s. With the slowest of
those, a whole answer holds its slot for ~6.5 s: ~5.3 s of LLM and ~1 s of our own work (embedding, search, rerank).

**A repeated question is 1 call** (2 for a follow-up): the expansion comes from a cache
([expansion_cache.py](src/ragapp/expansion_cache.py)). The expansion depends only on the question, the model and the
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
requests open at the BUas server at any moment, however many students or API copies (the load test checks this). The
most the app answers is 4 slots / 6.5 s ≈ 37 questions a minute (measured: 40). With no queue, a question that finds
every slot taken is refused at once ("unavailable, try again in a few seconds"); how often that happens, for
questions arriving at random, is the Erlang B formula (the textbook model of a system that turns away what it cannot
serve at once):

| questions a minute | 2 slots | 4 slots | 6 slots |
|---|---|---|---|
| 5 | 8.9% | 0.2% | 0.0% |
| 10 | 22.4% | 2.0% | 0.1% |
| 20 | 43.1% | 11.7% | 1.8% |

4 is the fewest slots that turn away under ~2% at 10 questions a minute. That rate is a peak: at it, the whole daily
budget below is gone in 30 minutes. A busy evening (half of 300 questions in two hours) is ~1.3 a minute. More slots
would ask more of the shared server at once for no gain a student would notice. So there is no waiting line either:
it would only help at rates the daily budget cannot keep up anyway.

**`SERVER_QUESTIONS_PER_DAY` = 300: how much.** 600-900 calls and ~0.75 million tokens read a day, at most. BUas
publishes no limit; the only data point is that a lecturer's server disabled an account after ~900 calls in a day and
a half (~600 a day), so 300 is a ceiling at that level, not a target. Lower it if BUas names a limit.

**`USER_QUESTIONS_PER_DAY` = 30 per invite code.** One long study session (a question a minute for half an hour).
The server's budget holds ten such days (300 / 30), which suits about 30 codes: overbooked like airline seats, because
not every student asks every day. On a day when more than ten students use their whole day, the budget runs out and
the rest are told when it is available again; a guaranteed share would be 300 / 30 = 10 questions each, too few for
one session. With 100 a code (before), three codes could use up the day for everyone.

**Load test** ([loadtest/](loadtest)): N simulated students, each with their own invite code, ask through the proxy as
fast as they can (the next question as soon as the answer is done; after a 503 they wait its `Retry-After`), 60 s per
level, on a throwaway copy of the docker compose stack with the live index. The LLM is a fake
([fake_llm.py](loadtest/fake_llm.py)): it waits as long as the slowest BUas traces and sends dummy text, so the test
made no BUas calls. Results ([evals/results/loadtest_summary.json](evals/results/loadtest_summary.json)):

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

Replace the file in one step: write the new one next to it and rename it over the old one (a rename on the same disk
is atomic), never write into the file a reindex may be reading. A file cut off mid-line stops the reindex before it
changes anything (that line is not valid JSON), but one cut exactly at a line end looks like a smaller site, and
`--update` would delete the pages it lacks. (A full reindex keeps the version before it, for `--rollback`.)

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

`docker compose up -d` starts Qdrant (dashboard at http://localhost:6333/dashboard, which asks for the API key),
Redis, two copies of the API and an nginx proxy in front of them ([infra/proxy/nginx.conf](infra/proxy/nginx.conf)).
Only the proxy has ports: https on 127.0.0.1:8443, and plain http on 127.0.0.1:8000, traffic that never leaves this
computer. Over https it sends HSTS (browsers then use only https for the site, for a year). On a server, publish
`443:8443` and `80:8080` instead (8080 only redirects to https) and drop 8000. It sends each request to the next copy (round robin), and looks the
copies up again every 10 seconds in Docker's DNS, so a copy that restarted with a new address is used again without
a reload. Any copy can answer any request: the question limits, answer slots and profiles are in Redis, the index
in Qdrant, and the invite codes in Redis too. If one copy crashes, nginx sends its requests to the
other (only requests not yet sent to the crashed one: a question it was answering fails), and Docker restarts it.
The proxy passes answers through as they stream, and writes no access log (the API logs every request itself,
without addresses). `docker compose logs api` shows both copies' lines, each prefixed with its container
(`api-1`, `api-2`). `/metrics` is not served through the proxy (404): a Prometheus server on compose's network
would scrape each copy at its own address. Checked on a separate compose project (2026-12-03): 69 requests went 35 / 34 to the two
copies; a study year saved through one was read back the same six times in a row; with
one copy stopped, 12 of 12 requests were answered, and the copy got requests again once restarted. Qdrant's port is open to this computer only, and with the key another program on this computer
cannot read or delete the index either. The key travels unencrypted (plain http inside Docker's network or on this
computer; qdrant-client warns about it once): over a real network Qdrant would need TLS as well. The image
holds only the code and its locked dependencies; compose mounts the model files (`models/`, downloaded once by the
indexing commands above), passes `.env`, and embeds questions with compose's own Ollama (on the CPU; a question is a few words). That
Ollama is healthy only when it holds the embedding model under the ID the live index was built with, and the API
starts only then: another build of the model would give vectors the index does not match, and search would quietly
get worse. The reindex runs on this computer and uses the Ollama app here (port 11434, the GPU), with the same model;
a reindex with a new build of it changes the ID in `docker-compose.yml`. With `LLM_BACKEND=ollama` the answering
model would come from compose's Ollama too, on the CPU: for local answers run the API outside Docker. The API reads no course files: page text,
also the block page with the week plan for the "Student" line, comes from Qdrant. The block page is kept per index
version for a minute, so it is read about once a minute, not for every question; a reindex or an update of the
page reaches it within that minute. In the
container model downloads are switched off (`HF_HUB_OFFLINE=1`). The API loads the keyword and reranker models when it
starts, not on the first question, so missing model files stop the start with an error. `/health` answers 503 until Qdrant has the
collection with its three vectors, Ollama the embedding model and the LLM server the answering model, and
until Redis answers a ping. Its
result is kept 30 seconds and refreshed by one background thread, so a request never waits for a check: a burst of
`/health` calls while a service is down gets the last result at once (with its age, `age_s`) and costs one check,
not a worker thread each. Until the first check is done it answers 503 `{"status": "checking"}`. It also warns
(`checks.calendar.warning`, status still `ok`) from 60 days before `calendar.yaml` runs out (now: 29 August 2027):
after that the assistant knows no weeks or blocks, and the file needs the next academic year. Both containers
restart after a crash; the API starts only once Qdrant's `/readyz` says it can serve searches. Docker's own health
check of the API asks `/health/live`, which only says the API process answers and asks no other service, so the
check never calls the shared LLM server (`/health` does, so it is for people and uptime checks, not a check every 30
seconds). The proxy starts once a copy is healthy. Docker does not restart an unhealthy container (its restart
policy acts only when the process exits), so a copy that hangs without exiting stays in nginx's rotation until it is
restarted by hand; restarting unhealthy containers needs an orchestrator (Kubernetes' liveness probe, for example).

**Locked down** (`x-hardened` in [docker-compose.yml](docker-compose.yml), for every container): if a bug let someone
run commands inside one, they could not change its programs (the file system is read-only; only its volumes and
small in-memory folders are writable), use root's special rights such as changing file owners (all dropped; nginx
gets back the three it needs to run its workers as its own user) or gain them through a setuid program
(`no-new-privileges`). The API and Redis run as ordinary users. Redis gets its password from a config file in memory,
not on its command line, which `ps` on the Docker host shows to every user. Each container has a memory limit, about
twice what it used on the full stack (API 390 MB a copy, Ollama 1.3 GB with the model, Qdrant 110 MB): one that
grows past it is restarted, instead of the computer running out of memory for all of them. `docker compose stop`
gives the API 2 minutes, so the answers in progress finish (the longest takes 105 s; Docker's default 10 s would cut
them off). Images, the base image and CI's actions are pinned by digest or commit: a tag can be pushed again with
other contents. Checked on the full stack (2026-12-03): every service healthy under its limit; writing to `/app`
fails, the API has no capabilities and runs as uid 1000; stopping the API while it answered waited for the answer
(40 s), whose stream ended normally.

**Behind a reverse proxy** (compose's nginx, or one for HTTPS): every request then arrives from the proxy's address,
and the cookie would lose its `Secure` flag. uvicorn
reads the proxy's `X-Forwarded-For` / `X-Forwarded-Proto` headers, but only from the addresses in
`FORWARDED_ALLOW_IPS` (default: `127.0.0.1,::1`). Never `*`: anyone who can reach the API could then send
`X-Forwarded-For` and `X-Forwarded-Proto` and claim any address, or that it came over https. Compose's network has a fixed range, the proxy a fixed
address in it (192.168.233.10, outside the part Docker hands out to the other containers), and the API trusts that
address alone; nginx replaces the header with the address it sees (`$remote_addr`, never appending to what the
client sent), and sends `X-Forwarded-Proto: https` over https, so the cookie is `Secure`. If that range is in use on
your computer (another network, a VPN), change it and the two addresses in docker-compose.yml. Checked (2026-12-03):
a made-up `X-Forwarded-For` through the proxy is ignored, and a container that calls an API copy directly with one is
seen at its own address. For the API run without compose behind another proxy, set it in `.env` to the address
the proxy connects from, as the API sees it. A further proxy in front of compose's nginx would need nginx to trust
and pass on its headers instead.

**Logs** ([logs.py](src/ragapp/logs.py)): one JSON line per request (method, path, status, milliseconds until the
last byte, so a streamed answer counts in full) and one per answer (streamed or not; done, cancelled or failed; the
seconds of each step; the trace id). `docker compose logs api` shows them; a log collector can count refusals (401,
429, 503) and failures and chart the timings. They hold no question, answer, network address or user id. uvicorn's own
access log is off in the container because it writes the address and the query string.

**Metrics** ([metrics.py](src/ragapp/metrics.py)): `GET /metrics` gives the running totals in Prometheus' text
format, for a Prometheus server to scrape and chart or alert on: requests by route and status
(`ragapp_requests_total`, `ragapp_request_seconds`), refusals by reason (`ragapp_refusals_total`: 401 without a valid
invite code, 429 for a question limit, 503 when busy, when the LLM server is down or past the deadline), answers by how they ended
(`ragapp_answers_total`) and the seconds of each step (`ragapp_answer_seconds`: rewrite, retrieve, generate, total).
Routes are labelled by their template and any other path as `other`, so random paths cannot add series. The counts
are per API process (Prometheus tells processes apart). No user content; still, the proxy answers `/metrics` with
404, so only services on compose's network can read it.

Reindexing never takes search down ([reindex.py](src/ragapp/reindex.py)). The app searches one name, a Qdrant
alias (a name that points at a real collection). `python -m ragapp.reindex` builds a new version under a new name,
every chunk with its three vectors in one point, and then points the alias at it, which Qdrant does atomically: a
search sees the old or the new version, never a missing one. The version that was live before stays, and
`python -m ragapp.reindex --rollback` points the alias back at it; older versions are deleted. Indexes in the
layouts before 2026-12 (a plain collection, three collections, chunks without page fingerprints) are not supported
any more: rebuild them with one full reindex.

When only some pages changed, `python -m ragapp.reindex --update` embeds just those, into the live version, and
search stays up. Embedding is the slow part (12 minutes for all 3,812 chunks) and chunking is quick, so the update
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

The chat page asks a student's study year once per academic year and keeps it on the server (in Redis), keyed by the student's invite code (its hash, below). The block and week come from today's date and the academic calendar
([calendar.yaml](src/ragapp/calendar.yaml)); in the summer or outside the calendar the block is reported as unknown.
Today is the Dutch date (Europe/Amsterdam, [clock.py](src/ragapp/clock.py)), not the computer's: the container runs
in UTC, where a question at 00:30 on a Monday in Breda would still get Sunday's week.
`GET /profile` / `PUT /profile` read and save the year, `DELETE /profile` deletes it (the chat page's
"Delete my saved year"; the invite code stays, and so do the question limits' counters until they expire, within a day); `POST /ask` answers 409 until it is known, or takes `year` from
a client without the cookie (the browser extension). Its JSON body also takes `history` (the earlier turns, for
follow-up questions); the server keeps no chat state, the chat page sends the last three turns. `k`, the number of
passages the model reads, is at most 5 (`TOP_K`, the evaluated setting): each passage brings its neighbour chunks, and
more can overflow the local model's 8,192-token window (the measurement is in `config.py`). The reply holds the
answer, its sources (title and link), the question as searched, the step timings and the trace id; the passages the
model read are text from login-protected course pages, so they stay on the server (a response model names the
fields, and FastAPI leaves out the rest).
`POST /ask/stream` takes the same body and streams the answer while the model writes it (one JSON object per line:
the sources, then pieces of the answer, then the full result); the chat page uses it, and if the page is closed the
answer stops at its next piece. The API answers at most `MAX_CONCURRENT_ANSWERS` questions at a time (all its
copies together); more get 503 at once. Embedding the question waits at most 15 seconds (`QUESTION_EMBED_TIMEOUT`;
milliseconds once Ollama holds the model, about 2 s to load it), outside the deadline below, so the longest answer
is the deadline plus that, and the answer slot and the proxy's read timeout last longer. A question has `ANSWER_DEADLINE_SECONDS` for all its LLM calls together (2-3: the follow-up
rewrite, the query expansion, the answer): each call gets only the time that is left, and past it the answer fails
with 503 and frees its slot ([llm.py](src/ragapp/llm.py)). A server problem (no connection, timeout, 429, 5xx) is
tried once more within that time, never once part of the answer was streamed; the LLM clients' own retries are off
(the OpenAI SDK's default of 2 retries would give each try the full timeout again). After 3 server problems in a row
the LLM server counts as down: for 30 seconds every question gets 503 at once, before it takes a slot or uses up a
question, and then the server is tried again (a "circuit breaker"). `today` and `block` (to try other dates, also `?today=` in the chat page's address) work only
with `TEST_OVERRIDES=1`.

Invite codes ([invites.py](src/ragapp/invites.py)): BUas offers no login the assistant could use, so only a student
with an invite code can use it. Whoever runs the assistant makes one code per student and hands it out:

```
docker compose exec api python -m ragapp.invites create 30      # prints 30 new codes, only now: keep them
docker compose exec api python -m ragapp.invites revoke <code>  # it stops working at once; its saved year is deleted
```

(Outside Docker: `uv run python -m ragapp.invites ...`, with `REDIS_URL` in `.env`.) A student types the code once: the
chat page sends it to `POST /invite-code`, which keeps it in an HttpOnly cookie for 400 days; the extension keeps it in
its storage and sends it as `X-Invite-Code`. A request about a student (`/profile`, `/ask`) without a valid code gets
401, and the page asks for the code. The same code on another device is the same student, with the same limits and
saved year: sharing a code shares one student's questions, it never makes more. A code is 24 random characters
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

Question limits ([limits.py](src/ragapp/limits.py)): each student (each code) gets a number of questions per minute
and per day, and the whole server one budget per day, so the shared LLM server never gets more than that (2-3 calls
per question). A student's daily limit must stay below the server's budget (the API refuses to start otherwise), so
one code can never use up the day for every other student. There is no limit per network address: every question
already belongs to a code, and a whole campus behind one address would share it. With the defaults, three codes
together would need ten codes at their full day (10 x 30 = 300; see "Capacity"); the person who handed them out can revoke them. Past a limit the API answers 429 with `Retry-After`, and the chat page shows
which limit and when to ask again ("The limit is 10 questions a minute. You can ask your next question in 40
seconds."), as plain text with the question kept in the box. The wording follows common error-message guidance
(NN/g, GOV.UK, Microsoft): name the limit instead of judging the student, say when it is available again, apologise
only when the whole service is out for the day. A 503 (busy) does not use up a question.

Shared state ([shared_state.py](src/ragapp/shared_state.py)): the invite codes (their hashes), the question limits,
the answer slots and the profiles are kept in Redis (`REDIS_URL`, required), so that several copies of the API behind a load balancer
count the same questions, share the slots and know the same students. There is one code path: the tests run it
against fakeredis, a Redis in memory, and CI's integration job against a real Redis. Every key but an invite code's expires (a code lasts until it is revoked): a limit's
window when it ends, a slot after the longest answer, a profile 400 days after its last save (as its cookie does). Redis
has a 256 MB cap and refuses writes past it (`noeviction`, so the API answers 503) rather than drop keys. A limit is one Redis key per
window, which Redis deletes when the window ends; one Lua script checks every window and counts the question in all of
them or in none, as one step that no other command can interleave with, so two copies can never both take the last
question. An answer slot is a member of a sorted set, scored with the time it runs out
(`ANSWER_DEADLINE_SECONDS` + 30 s): a copy that crashes mid-answer cannot hold its slot forever. Kept per copy on
purpose: the LLM circuit breaker (each copy finds out on its own that the LLM server is down, after at most 3 failed
calls), the `/health` and block-page caches (refreshed within a minute) and the metrics (Prometheus reads every copy).
If Redis does not answer (within 2 seconds), the request gets the same 503 as a down LLM server ("try again in 30
seconds"), and a slot it took goes back.

Browser protections ([security_headers.py](src/ragapp/security_headers.py)): every response says what the browser may
do with it. The chat page's Content-Security-Policy allows only the script and style written in the page, by their
SHA-256 (computed when the API starts), and requests only to its own server: a script that somehow got into the page
would not run. API responses may run nothing (`default-src 'none'`); no other site may frame either
(`frame-ancestors 'none'`, `X-Frame-Options`); `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` and
`Cache-Control: no-store` complete the OWASP REST Security Cheat Sheet's list. The API's own documentation (`/docs`,
`/redoc`, `/openapi.json`) is off unless `API_DOCS=1`. A request body over `MAX_REQUEST_BYTES` gets 413 before the
API reads it (FastAPI's `max_body_size` counts the bytes as they arrive, also without a `Content-Length`): the field
limits only apply once a body is in memory.

Settings live in [src/ragapp/config.py](src/ragapp/config.py); the main ones can be overridden with environment variables:

| Variable | Default | Options |
|---|---|---|
| `RERANK_CANDIDATES` | `30` | chunks the reranker re-sorts |
| `NEIGHBOURS` | `1` | chunks before/after each context chunk added to its passage; `0`: off |
| `MAX_CONCURRENT_ANSWERS` | `4` | questions answered at a time, by all API copies together; more get 503 |
| `REDIS_URL` | none | `redis://:password@host:6379/0`: keep limits, answer slots and profiles in that Redis, shared by every API copy (docker compose sets it). Required: the API does not start without it |
| `ANSWER_DEADLINE_SECONDS` | `90` | seconds one question may spend on all its LLM calls together; past it, 503 |
| `TEST_OVERRIDES` | `0` | `1`: the API accepts `today` / `block` from the client (tests, demos) |
| `QDRANT_API_KEY` | none | Qdrant's API key (see above); unset, no key is sent, for a Qdrant started without one |
| `MAX_REQUEST_BYTES` | `262144` | the largest request body (256 KiB; the largest valid question is ~205 KB); more gets 413 |
| `API_DOCS` | `0` | `1`: serve the API documentation at `/docs` (development; it lists every route and field) |
| `USER_QUESTIONS_PER_MINUTE` / `_PER_DAY` | `10` / `30` | questions per student (per invite code); per day below the server's budget |
| `SERVER_QUESTIONS_PER_DAY` | `300` | questions the whole server answers per day (2-3 LLM calls each) |
| `LLM_BACKEND` | `buas` | `ollama`: answer locally with `qwen3:8b` (no BUas account needed) |
| `LLM_MODEL` | `qwen3.8-27b` | another model the BUas service offers; with `ollama`, default `qwen3:8b` |

The BUas backend reads `BUAS_LLM_BASE_URL` and `BUAS_LLM_API_KEY` from a git-ignored `.env` file in the project
folder (the BUas service needs the campus network or VPN). Embeddings and the eval judge stay local either way.

### Browser extension (optional): the chat in Chrome's side panel

[extension/](extension/) is a Chrome extension (Manifest V3) that opens the same chat in the side panel, next to
the course page a student is reading. To try it: `chrome://extensions` → Developer mode → Load unpacked → choose
the `extension/` folder, then click its toolbar icon.

- It is only the window: it calls the API (default `http://localhost:8000`, from `docker compose up -d`). The search,
  the index and the LLM key stay on the server; an extension can be unpacked by anyone, so it never holds a key.
- It asks for the invite code once, keeps it and sends it as `X-Invite-Code` with every request. Another server
  needs its own code: it answers 401, and the code is asked again.
- Permissions: the side panel, its own storage (the invite code, the study year and the server address) and the
  API's address. It reads no web pages. Another server address can be set under ⚙; Chrome then asks
  once for that address only.
- Like the web page, it asks the study year again when a new academic year starts: it keeps the academic year the
  year was given in and sends it as `year_given_in`; from an earlier academic year the API answers 409.
- For real students the API would run inside the BUas network (as the BUas LLM service does) and check a BUas login
  on every request; that login needs BUas IT to register the app, so invite codes stand in for it.

### Tracing (optional): every step of every question in Langfuse

With `TRACING=1` each question becomes one trace: the search queries, the candidate pages and their scores, the
reranked order, the pages the model saw, and every LLM call with its model and token counts, with the time of each
step. An eval run made with tracing on can get its grades attached to each question's trace:
`uv run python evals/push_scores.py <run>` (Claude's correctness, faithfulness and citation grades, and the rank of
the right page). The spans are plain OpenTelemetry (OTLP
over HTTP), so any compatible backend works; the setup below runs a self-hosted [Langfuse](https://langfuse.com) on
your own PC, because traces contain course page ids.

```
uv run python infra/langfuse/setup.py      # downloads Langfuse's compose file (pinned), writes random secrets
cd infra/langfuse && docker compose up -d  # 6 containers, reachable from this PC only; `docker compose stop`
```

Add the lines of `infra/langfuse/app.env` to `.env`, run a question, and open http://localhost:3000 (the login is
`LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD` in `infra/langfuse/.env`). Questions, queries and answers are
user content and are only recorded with `TRACE_CONTENT=1`; chunk texts never are.

- Langfuse uses about 3 GB of RAM while running. If it is not running, questions still work: the app prints an
  export warning and needs a few seconds more to exit (`TRACING=0` turns it off).
- Keep `infra/langfuse/.env`: its passwords are inside the data volumes. Without it, the only way back is
  `docker compose down -v`, which deletes the stored traces.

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
