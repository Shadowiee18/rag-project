# Evaluation and experiment log

Every change to the system was measured here before it was kept. This file is the full record, in the order the
experiments ran, including the ideas the numbers rejected. The headline numbers are in the [main README](../README.md); every before/after table is in [Results summary](#results-summary).

## Results summary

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
block" does not find that block's pages (the known next-block weakness in the main README's [known limitations](../README.md#known-limitations)); with the earlier turn the model now
says "I don't know" there instead of describing the current week. A first version of the check ("And week 9?" after
the dates of week 2) passed 10 of 10 even without the earlier turn, because the question names its week; it was
replaced.

**Week plan for time questions (Phase 7).** A time question ("whats due this week", "do i have any lectures
tomorrow") from a student whose block is known also gets that block page's week plan for the days asked, dated by the
calendar, as one passage (`SCHEDULE_PASSAGE=1`, default). Student questions, the same day with it off and on, both runs
graded blind in one pack by two Claude graders:

| | Development (19) | Test (14, run once) |
|---|---|---|
| Right behaviour | 14 -> 18 (both graders) | 10 -> 12 (both graders) |
| Correct | 5 -> 9 and 4 -> 8 of 14 | 5 -> 6 of 12 (both) |
| Unfaithful answers | 6 -> 4 and 4 -> 2 | 2 -> 1 and 1 -> 0 |
| Changed answers | 6: 5 better, none worse | 4: 3 better, none worse |

The page-style questions have no block, so the passage never fires there (32 of 32 answers the same text).

**Checking the evaluation itself (Phase 4).** No pipeline change; the measuring was checked before measuring more
(details in the "Phase 4" sections below):

| | Before | After |
|---|---|---|
| Student question labels | written once, 31 of 33 approved in bulk | relabelled by two blind labellers: 33 / 33 agree; 4 now "clarify", 3 "don't know", 8 answer pages changed |
| Same setup run 3 times on dev | swung between 4 and 6 right answers | identical answers, word for word: the pipeline is deterministic, the swing was the grading |
| Two graders on the same answers | kappa 0.33-0.57 (local 8B judge vs Claude, old labels) | 41 / 42 same correctness (kappa 0.92 on student questions), 51 / 51 same behaviour verdict |
| Scoring bugs fixed | `n/a` answers counted as wrong; good "I don't know" scored 0; good declines scored as missing "I don't know" | |

Baseline on the checked development set (the default before Phase 7): student questions 5 of 14 answerable right, 9 of 19 with
the right behaviour, and the largest group of failures is 4 over-refusals ("I don't know" to a question the site
answers); page questions 27 of 28 right, 31 of 32 with the right behaviour. Labellers and graders are Claude; two of
the same model agreeing shows consistency, not that the labels are right.

- **Page-style** questions are written from the pages and use their vocabulary. **Student-style** questions come from
  a real student and are short, vague and date-dependent ("vpn?", "whats due this week"). They are much harder.
- The best configuration measured (hybrid search + cross-encoder reranker) reaches 96% / 100% / 86% on page-style
  questions, but takes 9.5 s per answer on this hardware. The default gives up 3-4 page-style questions to answer in
  under 5 s.

## Method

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
  are treated as rough; retrieval numbers are exact. From Phase 3 on, Claude is the only judge (blind, rubric v1.2 then, v1.5 now; two independent graders through
  `evals/grade_packs.py`, reported by `evals/score.py`): the answering model may now be larger than the local 8B judge, and a judge weaker than the model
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
  (rubric v1.3, now v1.5): whether an answer answered, asked back, said it didn't know or declined, and whether that was right,
  with a CRAG-style score (right +1, partial +0.5, abstained 0, wrong -1).
- **CI**: Ruff's error checks (unused imports, undefined names) and 940 unit tests on every pull request and every push to main. They need no LLM, database or course data: the models are faked, Qdrant runs in memory and Redis is a fake. An integration job then runs the Qdrant and Redis store tests (search, reindex and update, limits, answer slots, profiles, shared state) again on real servers, the same versions docker compose runs, started by GitHub Actions for the job (`services:`); locally the same with `TEST_QDRANT_URL` / `TEST_REDIS_URL` ([tests/conftest.py](../tests/conftest.py)). The API's Docker image is built too, and its code imported inside it as the non-root user (never pushed).

## Running the evals

The switches these experiments used (`HYBRID=0`, `QUERY_REWRITE=1`, `SCOPE_MODE=boost`, `RERANK_KIND=cross`,
`CHUNK_HEADINGS=1` and the like) were removed from the code once each was decided, so the code has one path: what the
numbers chose. Every run below used the code of its time; to rerun one, start from commit `a36937b` (the last one
with all switches) or the commit the section names. The Phase 4-5 block search, course map and E0 labelling code is
at the tag `archive/course-map-block-search`.

```
uv run python evals/run_eval.py --name my_run                                       # page-style dev split
uv run python evals/run_eval.py --name my_run --golden evals/golden_student.jsonl   # student-style dev split
uv run python evals/score.py my_run        # agreement with the strong judge's grades, if present
uv run python evals/groups.py              # how many questions per question type x segment (empty cells included)
uv run python evals/groups.py --run my_run # a saved dev run's numbers per question type and segment
```

| File | What |
|---|---|
| `run_eval.py` | runs the full pipeline per question; writes `results/<run>.jsonl` and `results/<run>_summary.json` |
| `groups.py` | coverage (questions per question type x segment) and a saved dev run's numbers per group |
| `score.py` | judge agreement (Cohen's kappa) and chunk-level evidence from saved runs |
| `push_scores.py` | attaches a traced run's grades (Claude's, and the right page's rank) to its traces in Langfuse |
| `judge_rubric.md` | rubric for the strong judge (correctness, faithfulness, citations, behaviour) |
| `compare.py`, `stats.py` | two runs question by question: 95% intervals, McNemar, paired bootstrap |
| `golden_set.example.jsonl` | the question-file format |
| `results/*_summary.json` | the numbers of every run (committed); per-question files stay local (course material) |

## Phase 1: baseline and first retrieval fixes

Golden set: 62 questions (54 answerable, 8 unanswerable). Local `qwen3:8b` + `qwen3-embedding:0.6b`, top 5 chunks.

| Run | What changed | hit@1 | hit@5 | MRR@10 | all pages in context | correct* | wrong* | false "I don't know" | unanswerable refused |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | naive 1500-char chunks | 59% | 87% | 0.71 | 80% | 33% | 7% | 9% | 7/8 |
| `exp1_headers` | + "Year 2 · Block B · title" header on every chunk | 63% | 87% | 0.73 | 80% | 39% | 4% | 7% | 7/8 |
| `exp2b_filter` | + year/block filter read from the question | 67% | 93% | 0.77 | 87% | 41% | 2% | 4% | 6/8 |
| `exp3b_user_year` | + student's own year when the question names none (simulated) | **70%** | **93%** | **0.80** | **87%** | **44%** | 2% | 4% | 7/8 |

\* judged by the same local model against the expected answer: treat as rough. Retrieval numbers are exact.
With 54 answerable questions, one question ≈ 2 points.

Lessons so far:
- Most baseline misses were year/block questions: every block has look-alike "DataLab"/deadline pages,
  and chunks didn't say which block they came from. Headers + filtering fixed most of them.
- The eval caught a bug: questions naming two blocks ("Block A and Block B") only kept the first.
- "Right page in top 5" is too generous: big block pages have 20+ chunks, and the retrieved one
  often isn't the chunk with the answer (b14, b27). Next: measure whether the answer *chunk* is retrieved.
- Baseline latency (10 s) was an eval bug (Ollama reloaded the model on every call); real answers take ~2 s.

## Phase 2 start: better metrics, a strong judge, and real student questions

Same system as `exp3b_user_year`. Two question sets:
- **page-style** (62): written from the pages; uses their vocabulary.
- **student-style** (31): written from a Year 2 Block B student's real questions ("what do i have to do for today",
  "is using llm allowed", "vpn?"), with context today = 2026-11-24, Year 2, Block B. Approved by that student in bulk.

| Set | right page in top 5 | **all answer evidence in top 5** | correct (local judge) | correct (Claude judge) |
|---|---|---|---|---|
| page-style | 93% | 61% | 44% | 63% |
| student-style | **50%** | **18%** | 14% | not graded yet |

Findings:
- **Page-level hit@5 was hiding a chunk-level problem.** With evidence phrases (short exact quotes that hold the answer),
  only 61% of page-style questions get all their answer chunks into the top 5, against 93% for "right page".
- **Real student questions are much harder.** Short, vague, date-dependent questions ("whats due this week") drop
  retrieval from 93% to 50%. The system has no idea what "today" or "this week" is.
- **A hub page.** One prompt-engineering page full of generic instructions ("your task is…") lands in the top 5 for
  20 of 31 student questions: it is vaguely similar to every short question.
- **Judges.** Claude graded all 62 page-style answers blind with [judge_rubric.md](judge_rubric.md) (v1.1).
  The local judge agrees on 76% (Cohen's kappa 0.57): reliable when it says "correct", too harsh with "partial",
  and it missed two wrong answers. Faithfulness (Claude): 84%. Citations pointing at the right chunk: 61%.
  No human checked the Claude grades.
- **The eval set had two stale/incomplete answers** (a07 EU AI Act dates, which two course pages disagree on; b10 missing
  "neutral"). Fixed.

## Query rewriting v1: rejected

An LLM (`qwen3:8b`) rewrote each question into a search query, given the student's date/year/block/week
(`student.py` finds today's week in the dated week rows on the student's block page).

| Set | hit@5 without → with rewrite | wrong answers | false "I don't know" |
|---|---|---|---|
| page-style | 93% → **61%** | 2% → 7% | 4% → 11% |
| student-style | 50% → 54% | 18% → 7% | 14% → 4% |

The 8B model copied "Block B" from its prompt examples into 34 of 62 queries (even when the student context had no
block) and dropped key terms ("Keras" disappeared from a Keras question). Guards in code fixed some cases but not this.
Kept: the "Student: today is…" line in the answer prompt (fewer wrong answers on student questions).
Rejected: letting the LLM freely edit the search query. Next design: the code adds date/block context, the LLM only
expands vague words, and both queries are searched and merged (multi-query + RRF).

## Method from here: dev / held-out test

Both question sets are split 50/50 per question type (seed 2026): page-style 32 dev / 30 test, student-style 17 / 14.
Per-question failures are only inspected on **dev**; **test** is reported as totals only.
Cleaning rules come from a corpus-only EDA ([analysis/corpus_eda.py](../analysis/corpus_eda.py)), not from eval failures.

## Cleaning and query rewriting v2: four-way dev comparison

Dev split only. Page-style: 28 answerable + 4 unanswerable (one question ≈ 3.6 points).
Student-style: 15 answerable + 2 unanswerable (one question ≈ 6.7 points). Correct/wrong are local-judge labels.

| Set | Config | hit@1 | hit@5 | MRR@10 | all evidence @5 | correct | wrong | false "I don't know" | unanswerable refused | median latency |
|---|---|---|---|---|---|---|---|---|---|---|
| page | `base` | 64% | 89% | 0.76 | 57% | 39% | 4% | 4% | 3/4 | 3.6 s |
| page | `clean` | 64% | 89% | 0.76 | 57% | 39% | 4% | 4% | 4/4 | 3.5 s |
| page | `v2` | 64% | 93% | 0.76 | 54% | 36% | 7% | 7% | 4/4 | 4.5 s |
| page | `clean_v2` | 64% | 93% | 0.76 | 54% | 39% | 7% | 7% | 4/4 | 3.9 s |
| student | `base` | 33% | 47% | 0.38 | 20% | 13% | 13% | 7% | 2/2 | 3.6 s |
| student | `clean` | 33% | 47% | 0.38 | 20% | 13% | 13% | 7% | 2/2 | 3.5 s |
| student | `v2` | 33% | 53% | 0.42 | 27% | 13% | 7% | 0% | 2/2 | 3.6 s |
| student | `clean_v2` | 33% | 53% | 0.43 | 27% | 13% | 7% | 0% | 2/2 | 4.0 s |

`clean` = `CLEAN_CORPUS=1` (454 of 506 pages; templates left out of search). `v2` = `QUERY_REWRITE=2`.

Findings:
- **Noise floor.** `v2` and `clean_v2` retrieve the same pages on page-style, yet "correct" differs by one question:
  answer generation and judging alone move a score by about one question. Every difference below is one or two questions.
- **Cleaning: neutral on retrieval.** No question's rank or evidence changed. It does tidy the context: template and
  near-empty pages held 6 of 160 top-5 slots (page) and 3 of 85 (student) before cleaning; none of those swaps decided
  whether the answer got in. One more unanswerable question was refused (within noise).
- **Rewrite v2: a trade, not a win.** It helps short, vague student questions ("vpn?", "presentation how long",
  "next week" questions): student hit@5 47% → 53%, all evidence 20% → 27%, wrong 13% → 7%, each one question.
  It slightly hurts long, precise page-style questions: the expansion adds synonyms that pull in loosely related chunks,
  and RRF pushes the exact answer chunk from rank 5 to 6 (all evidence 57% → 54%, wrong 4% → 7%). It adds an LLM call
  (+0.4 to 0.9 s median on page-style).
- **Bug found in v2:** in 1 of 49 queries the model copied the prompt's example format ("question -> query") into its
  output. Not fixed yet (v2 is off); strip that pattern when v2 is revisited.
- **Bug found in cleaning (fixed):** merging an exact duplicate kept only the surviving copy's year/block, so a page shared by
  Year 1 Block A and Block B became invisible to the Block B filter. The merged page now keeps every block its copies were in.
  No dev question searches that page with a block filter, so the numbers above are unaffected.

Defaults decided:
- `CLEAN_CORPUS=1` (and `COLLECTION` follows it: `adsai_chunks_clean`): no measurable cost, cleaner context, smaller index.
- `QUERY_REWRITE=0`: v2's gains and losses are each about one question, and it costs an extra LLM call.
  Its failure mode (answer chunk just outside the top 5) is what a reranker fixes, so v2 is re-tested together with reranking.

## Reranking: a cross-encoder re-sorts the top 30

Vector search fetches 30 chunks; a cross-encoder (fastembed, ONNX on CPU) reads each one together with the question
and the best 5 go to the LLM. Baseline is `clean` (the current default). Dev split only.

| Set | Config | hit@1 | hit@5 | MRR@10 | all evidence @5 | correct | wrong | unanswerable refused | median latency |
|---|---|---|---|---|---|---|---|---|---|
| page | `clean` | 64% | 89% | 0.76 | 57% | 39% | 4% | 4/4 | 3.5 s |
| page | `rerank_small` (MiniLM-L6, 0.08 GB) | 82% | 96% | 0.89 | 68% | 54% | 0% | 4/4 | 4.1 s |
| page | `rerank_base` (bge-reranker-base, 1.04 GB) | **96%** | **100%** | **0.97** | **82%** | **64%** | 0% | 4/4 | 9.8 s |
| page | `v2_rerank_base` (+ rewrite v2) | 96% | 96% | 0.96 | 82% | 61% | 0% | 3/4 | 10.4 s |
| student | `clean` | 33% | 47% | 0.38 | 20% | 13% | 13% | 2/2 | 3.5 s |
| student | `rerank_small` | 33% | 47% | 0.39 | 27% | 20% | 0% | 2/2 | 4.0 s |
| student | `rerank_base` | 27% | 53% | 0.37 | 33% | 20% | 7% | 2/2 | 10.2 s |
| student | `v2_rerank_base` (+ rewrite v2) | **40%** | **73%** | **0.55** | 33% | 20% | 0% | 2/2 | 10.6 s |

Findings:
- **First clear win of Phase 2.** On page-style, `rerank_base` puts the right page first for 9 more questions and loses none;
  all answer evidence reaches the LLM for 7 more, losing none. Far beyond the one-question noise floor.
- **Size matters.** The small model gets about half of that gain at +0.6 s; the base model all of it at +6.5 s per question
  (CPU, 30 chunks of ~400 tokens).
- **Rewrite v2 pays off only with a reranker.** Its extra queries add candidates, and the reranker sorts them. On student
  questions hit@5 goes 47% → 73% (+4 questions), mostly "this week / next week" questions found through the student's
  week that the code adds to the query. Without a reranker those candidates landed just outside the top 5.
  On page-style it costs one question of hit@5 and one unanswerable refusal.
- **Latency is the price:** about 10 s per answer with the base model, against 3.5 s now.
- Correct/wrong are local-judge labels; retrieval columns are exact. (All runs were re-graded after two judge fixes,
  see "Eval fixes" below.)

## Known gap: questions about dates ("tomorrow", "next")

Tried by hand with the default system (rerank + v2), as a Year 2 Block B student on a Wednesday:
- **"do i have any lectures tomorrow"** → "no", for the wrong reason: it missed the block schedule and cited an *undated*
  lecture from another course page, giving it today's date. A made-up fact with a citation.
- **"when is the next lecture we have"** → it found the block schedule, then picked an entry from two days earlier.

Two separate failures:
1. **Retrieval:** the schedule is one long page split into ~13 chunks; the right day's entry competes with look-alike pages.
2. **Date reasoning:** an 8B model compares dates unreliably, even with today's date in the prompt.

Prompting won't fix date arithmetic, so the plan is code: a schedule tool (Phase 3, agent layer) that reads the dated entries
of the student's block page and keeps those from today onwards; the LLM only phrases the answer.
Both questions are now in the student-style set (dev split, since they were seen failing first), so the fix can be measured.
From here on student-style dev has 19 questions instead of 17: earlier student-dev rows are not directly comparable with new runs.

## Speed-up round 1: fewer candidates, shorter reranker input

Target: at most 5 s per answer. The default (strong reranker over 30 full chunks + rewrite v2) takes ~10 s, of which
~7 s is reranking on the CPU; rewrite + search + answer take ~3 s, so the reranker's budget is ~2 s.
`RERANK_MAX_WORDS` = words of each chunk the reranker reads (chunks are ~250 words; the LLM always gets the full chunk).

Page-style dev (28 answerable):

| Config | candidates | words read | hit@1 | hit@5 | all evidence @5 | rerank step | median latency |
|---|---|---|---|---|---|---|---|
| default | 30 | all | **96%** | 96% | **82%** | 7.0 s | 10.4 s |
| `v2_cand15` | 15 | all | 96% | 96% | 75% | | 6.2 s |
| `mw150_c30` | 30 | 150 | 86% | 96% | 68% | 4.0 s | 6.7 s |
| `mw100_c30` | 30 | 100 | 86% | 93% | 46% | 2.7 s | 5.3 s |
| `mw150_c15` | 15 | 150 | 86% | 96% | 61% | 1.7 s | **4.8 s** |
| `mw100_c15` | 15 | 100 | 82% | 96% | 54% | 1.2 s | **4.1 s** |
| `week_rerank` (rewrite mode 3, no LLM expansion) | 30 | all | 96% | 100% | 82% | | 10.5 s |

Student-style dev, now 19 questions (17 answerable; two date questions added, so not comparable with earlier student rows):

| Config | candidates | words read | hit@1 | hit@5 | all evidence @5 | median latency |
|---|---|---|---|---|---|---|
| default | 30 | all | 41% | **71%** | 29% | 8.9 s |
| `mw150_c30` | 30 | 150 | 41% | 71% | 29% | 7.3 s |
| `mw100_c30` | 30 | 100 | 53% | 71% | 29% | 5.6 s |
| `mw150_c15` | 15 | 150 | 24% | 53% | 29% | 4.6 s |
| `mw100_c15` | 15 | 100 | 41% | 59% | 29% | 4.3 s |

Findings:
- **The reranker needs the whole chunk.** Reading only the first 100-150 words, it misses answers that sit further down:
  page-style all evidence drops from 82% to 46-68%. The configs under 5 s give back 4 to 8 page questions of the
  reranking gain (and 2-3 student questions).
- **Fewer candidates costs less than shorter input**: 15 full chunks lose 2 page questions of evidence at 6.2 s.
- **Rewrite mode 3 (week phrase only, no LLM)** saves no time (the expansion call is ~0.3 s) and, on the earlier 17-question
  student set, dropped hit@5 from 73% to 53%: rejected. The LLM expansion carries v2's gain, not the week phrase alone.
- **Conclusion:** no free setting reaches 5 s without losing much of the gain. Defaults stay as they are; next is making
  the full-length reranker itself faster (int8 quantization) or moving its work to indexing time (late interaction / ColBERT).

## Speed-up round 2: int8 cross-encoder and ColBERT

Two ways to keep the reranker reading the whole chunk and still be fast:
- **int8**: the same cross-encoder with its weights stored as 8-bit integers (dynamic quantization, 1.1 GB -> 0.28 GB).
  On this CPU (AVX-512 VNNI) it reranks 30 chunks in 2.9 s instead of 5.8 s, with the same top-1 on 9 of 10 checks.
- **ColBERT** (`answerai-colbert-small-v1`, late interaction): every chunk's word-piece vectors are computed once at
  indexing time (5 min, own Qdrant collection); at query time only the question is encoded and Qdrant scores the
  candidates with MaxSim. 0.25 s for 30 or 100 candidates.

| Set | Config | hit@1 | hit@5 | all evidence @5 | rerank step | median latency |
|---|---|---|---|---|---|---|
| page | default (cross-encoder, 30) | 96% | 96% | 82% | 7.0 s | 10.4 s |
| page | `int8_c30` | 89% | 96% | 82% | 2.9 s | 6.1 s |
| page | `int8_c15` | **93%** | 96% | **75%** | 1.3 s | **4.1 s** |
| page | `colbert_c30` | 86% | 96% | 71% | 0.2 s | **3.9 s** |
| page | `colbert_c100` | 86% | 100% | 71% | 0.2 s | 4.4 s |
| student | default | 41% | 71% | 29% | 5.7 s | 8.9 s |
| student | `int8_c30` | 47% | 65% | 18% | 2.7 s | 6.0 s |
| student | `int8_c15` | 41% | 59% | 29% | 1.2 s | **3.7 s** |
| student | `colbert_c30` | 29% | **71%** | 24% | 0.2 s | 4.3 s |
| student | `colbert_c100` | 35% | 65% | 24% | 0.2 s | 3.9 s |

Findings:
- Both get under 5 s while keeping most of the reranking gain (far better than shortening the input).
- int8 is slightly better on page-style, ColBERT slightly better on student hit@5: 1-2 questions either way, within noise.
- More ColBERT candidates (100 vs 30) do not help: what vector search misses in its top 30 it also misses lower down.
  That points at recall, which is what keyword search (hybrid, next) adds.

## Eval fixes: judge label parsing, half answers, list depth

A code review of the eval found three bugs; each now has a test.
- **Judge labels** were matched as substrings in the order CORRECT, PARTIAL, WRONG, so a reply "INCORRECT" or
  "Partially correct" counted as CORRECT. Labels are now read as whole words.
- **Half answers.** Every answer containing "I don't know" was graded WRONG without asking the judge, including answers
  that give part of the answer and say "I don't know" about the rest. Now only a bare "I don't know" skips the judge.
  "I don’t know" with a curly apostrophe is recognised too.
- **List depth.** RRF lets a chunk ranked 12th in two lists beat one ranked 1st in a single list, so how deep the merged
  lists are changes the top of the result. The app (5 chunks) merged shallower lists than the eval (10 chunks), so the
  eval's top 5 was not always what the app gave the LLM (rewrite v2 or hybrid search without a reranker). Every merged
  list is now 20 deep. Runs with a reranker already used deeper lists and are unaffected.

All 52 saved runs were re-graded from their saved answers (`evals/rejudge.py`, a one-off script in commit 4e0d08d; no new search or generation). Retrieval
numbers do not change. Out of ~1,100 graded answers 38 labels moved: 26 half answers from wrong to partial (the fix),
and 12 flips between correct and partial in both directions. No answer went from correct to wrong, so the "INCORRECT"
misreading never actually happened. The 12 flips show the local judge is **not fully repeatable** even at temperature 0:
about 1 in 100 labels changes when the same answer is graded again. The tables above use the re-graded numbers; only the
"wrong" column moved (by one or two questions), "correct" is unchanged in every row. Local vs Claude judge: 76% same
label, kappa 0.57 (was 0.58).

## Hybrid search: BM25 keyword search + vector search

Vector search matches meaning and blurs exact rare words ("keras", "task 8", "Block B"). BM25 scores chunks that contain
the question's words, weighting rare words most. Both lists are merged with RRF (`HYBRID=1`, own Qdrant collection with
sparse vectors, built in 2 s). In hindsight this should have been the baseline *before* reranking, so the first rows
measure it alone. Dev split; `v2` = query rewriting v2; rerankers get 30 candidates (int8: 15).

Page-style dev, 28 answerable + 4 unanswerable (one question ≈ 3.6 points):

| Reranker | Search | hit@1 | hit@5 | hit@10 | MRR@10 | all evidence @5 | @10 | correct | wrong | median latency |
|---|---|---|---|---|---|---|---|---|---|---|
| none | vector | 64% | 89% | 93% | 0.76 | 57% | 68% | 39% | 4% | 3.5 s |
| none | vector + v2 | 64% | 93% | 93% | 0.76 | 54% | 68% | 39% | 7% | 3.9 s |
| none | **hybrid** | **75%** | 93% | 96% | **0.84** | **71%** | 75% | 43% | 0% | 3.8 s |
| none | hybrid + v2 | 71% | 96% | 96% | 0.83 | 68% | 79% | 43% | 0% | 3.8 s |
| cross-encoder (+ v2) | vector | 96% | 96% | 96% | 0.96 | 82% | 82% | 61% | 0% | 10.4 s |
| cross-encoder (+ v2) | hybrid | **96%** | **100%** | **100%** | **0.97** | **86%** | **86%** | **64%** | 0% | 9.5 s |
| int8, 15 (+ v2) | vector | 93% | 96% | 96% | 0.95 | 75% | 75% | 54% | 0% | 4.1 s |
| int8, 15 (+ v2) | hybrid | 93% | 100% | 100% | 0.96 | 71% | 82% | 61% | 0% | 5.0 s |
| ColBERT (+ v2) | vector | 86% | 96% | 96% | 0.90 | 71% | 75% | 50% | 0% | 3.9 s |
| ColBERT (+ v2) | hybrid | 86% | 100% | 100% | 0.92 | 71% | 79% | 54% | 0% | **3.7 s** |

Student-style dev, on the 17 questions every run shares (15 answerable + 2 unanswerable; the two date questions were
added after the vector-only runs; one question ≈ 6.7 points):

| Reranker | Search | hit@1 | hit@5 | hit@10 | MRR@10 | all evidence @5 | @10 | correct | wrong | median latency |
|---|---|---|---|---|---|---|---|---|---|---|
| none | vector | 33% | 47% | 47% | 0.38 | 20% | 27% | 13% | 13% | 3.4 s |
| none | vector + v2 | 33% | 53% | 67% | 0.43 | 27% | 33% | 13% | 7% | 4.0 s |
| none | hybrid | 40% | 47% | 67% | 0.46 | 27% | 40% | 20% | 7% | 3.7 s |
| none | hybrid + v2 | 40% | 60% | 73% | 0.52 | 27% | 33% | 20% | 7% | 3.9 s |
| cross-encoder (+ v2) | vector | 40% | 73% | 80% | 0.55 | 33% | 40% | 13% | 0% | 9.0 s |
| cross-encoder (+ v2) | hybrid | **53%** | **80%** | **87%** | **0.63** | **40%** | **53%** | 27% | 7% | 9.5 s |
| int8, 15 (+ v2) | vector | 47% | 67% | 67% | 0.53 | 33% | 40% | 13% | 7% | 3.7 s |
| int8, 15 (+ v2) | hybrid | 47% | 67% | 80% | 0.59 | 27% | 40% | 20% | 7% | 5.1 s |
| ColBERT (+ v2) | vector | 33% | 73% | 80% | 0.48 | 27% | 40% | 20% | 0% | 4.0 s |
| ColBERT (+ v2) | hybrid | 47% | 67% | 80% | 0.56 | 27% | 33% | 20% | 7% | **3.6 s** |

Findings:
- **Hybrid alone is the cheapest step so far.** Without any reranker, page-style hit@1 goes 64% → 75% (+3 questions) and
  all evidence in the top 5 57% → 71% (+4), for +0.3 s. That is about a third of the cross-encoder's hit@1 gain at a
  twentieth of its cost.
- **On student questions hybrid mainly adds recall**: right page in the top 10 47% → 67% (+3), but the top 5 only
  improves together with rewrite v2 (47% → 60%). Short questions have few keywords for BM25 to match.
- **With a reranker on top, hybrid finds what vector search never does.** Page hit@10 reaches 100% under all three
  rerankers (the same question missed it under every 30-candidate vector config; only 100 ColBERT candidates had found it). With the cross-encoder, student hit@5
  goes 73% → 80% and all evidence @10 40% → 53%: the best retrieval measured so far, but at 9.5 s.
- **Under 5 s, the configs differ by 1-2 questions** (noise). Hybrid + ColBERT is the fastest (3.6-3.7 s) and its
  reranking work is done at indexing time, so it does not slow down as the candidate list grows.
- **The price of the 5 s target**, against hybrid + cross-encoder: page hit@1 96% → 86% (-3 questions), all evidence @5
  86% → 71% (-4), student hit@5 80% → 67% (-2). About 6 s per answer saved.

Defaults decided: `HYBRID=1`, `RERANK_KIND=colbert` (30 candidates), rewrite v2 kept. The cross-encoder stays one switch
away (`RERANK_KIND=cross`) for when quality matters more than speed.

## Held-out test split (end of Phase 2)

Run once with the final default (hybrid search + ColBERT, rewrite v2), totals only. "Start" is the Phase 2 starting
configuration on the same test questions, computed from the early run that covered all questions (on the dev split
that run and `clean` give identical retrieval: 64% / 89% page-style, 33% / 47% student-style).

| Set | Config | hit@1 | hit@5 | all evidence @5 | correct | wrong | unanswerable refused | median latency |
|---|---|---|---|---|---|---|---|---|
| page (26 + 4) | start | 77% | 96% | 65% | 50% | 0% | 3/4 | 4.0 s |
| page (26 + 4) | default | 77% | 96% | 73% | 54% | 4% | 3/4 | 4.1 s |
| student (13 + 1) | start | 23% | 54% | 15% | 8% | 15% | 1/1 | 2.9 s |
| student (13 + 1) | default | 46% | 69% | 31% | 15% | 0% | 1/1 | 4.8 s |

- **Page-style: no page-level gain on test.** The starting point was already at 77% / 96%, against 64% / 89% on dev.
  The gain that remains is chunk-level: all answer evidence reaches the LLM for 2 more questions.
- **Student-style: better on every retrieval measure**, by 2-3 questions out of 13.
- **Dev overstated the page-style gain.** The default was chosen among many configurations on 28 dev questions, so part
  of its dev advantage is selection on that split. This is what the held-out split is for.
- **Disclosure:** some test questions were read in the Phase 2 start run, before the split was made. No change was
  made from per-question test results.

## Phase 3, step 1: results per question type and segment

Every question now carries two labels:
- **question type**, labelled by an LLM from the question text only (no results looked at): schedule, deadline,
  overview, rules, how-to, concept, people, out of scope. A question that asks two things gets the riskier label
  (deadline > rules > the rest). Every unanswerable question is "out of scope".
  **Not reviewed by a person.** Checking every label by hand does not scale, so the check is automatic: the question
  router (step 9) labels every question independently, and only the questions where the two labels disagree are
  reviewed. That also gives an estimate of the label error rate.
- **segment**, computed from the year/block metadata of the answer's source pages: a block (e.g. "Year2 BlockB"),
  "shared" (pages of no year), "several", or "none" (unanswerable).

Development runs now report every group separately; test runs stay totals only (enforced in `run_eval.py`).

**Coverage** (dev/test question counts; `-` = no question):

| type | Year1 BlockA | Year1 BlockC | Year2 BlockA | Year2 BlockB | Year2 BlockD | Year3 Semester1 | shared | several | none |
|---|---|---|---|---|---|---|---|---|---|
| schedule | - | - | - | 4/1 | - | - | - | - | - |
| deadline | 1/0 | - | 0/1 | 1/3 | - | 0/1 | 0/1 | 0/1 | - |
| overview | - | 1/0 | - | 1/1 | - | 1/1 | 1/0 | 3/2 | - |
| rules | - | - | - | 5/3 | 1/0 | - | 6/4 | 1/1 | - |
| howto | - | - | - | 1/0 | - | 0/1 | 8/5 | 1/1 | - |
| concept | - | - | 0/1 | - | - | - | 9/11 | - | - |
| people | - | - | - | - | - | - | - | - | - |
| out of scope | - | - | - | - | - | - | - | - | 6/5 |

Columns with no question at all are left out: Year 1 Block B and D, Year 2 Block C, Year 3 Semester 2, and the
year-level pages. So 8 of the 14 parts of the site have no development question, all schedule questions are
about one block, there are 2 development deadline questions, and none asks for a person or contact. This is why the
week lookup looked fine while working for 1 block out of 10.

**Baseline per group**: the current default (hybrid + ColBERT), from the saved development runs, no new run needed:

| Question type | Page-style: n, right page in top 5, correct | Student-style: n, right page in top 5, correct |
|---|---|---|
| schedule | - | **4, 0%, 0%** |
| deadline | 1, 100%, 100% | 1, 100%, 0% |
| overview | 5, 100%, 40% | 2, 100%, 0% |
| rules | 8, 100%, 75% | **5, 40%, 20%** |
| howto | 6, 100%, 50% | 4, 100%, 25% |
| concept | 8, 100%, 38% | 1, 100%, 100% |
| out of scope (refused) | 3 of 4 | 2 of 2 |

| Segment | n | right page in top 5 | all evidence @5 | correct |
|---|---|---|---|---|
| shared (page / student) | 21 / 3 | 100% / 100% | 62% / 67% | 52% / 67% |
| Year 2 Block B (student) | 12 | **42%** | **17%** | **8%** |
| several | 3 / 2 | 100% / 100% | 100% / 0% | 67% / 0% |
| other blocks | 1 each | | | |

- **Schedule questions fail completely** (4 of 4): no right page in the top 5, no correct answer. This is the case for
  the calendar route.
- **Rules questions asked the student way fail too**: 2 of 5 find the right page, against 8 of 8 when phrased like the
  page. Short phrasing ("is using llm allowed") is the problem, not the topic.
- **Retrieval is solved for shared pages** (100% right page in the top 5); what is left there is the chunk and the
  answer (evidence 62%, correct about half, local judge).
- Most cells have 1-5 questions, so these numbers show where to look, not how big a difference is.

## Phase 3, step 4: search filter and student week from the calendar

Step 2 added the official 2026-27 year calendar and a resolver. Step 4 uses them in the pipeline:
- **Search filter**: "next / last block" is resolved from the student's block and the calendar (Year 1 Block D →
  Year 2 Block A), and block names map to the folders each year uses (Year 3 has semesters). Before, a "next block"
  question searched the student's own block.
- **Student context**: the week number and its dates come from the calendar for every year and block; holidays and
  closed days are named. Before, the week was read from one block page's timeline format (1 of 10 blocks).
- The query rewrite adds no current-week phrase to "next block" questions.

**Regression check** (dev, default config, against the same config before the change):

| Set | Same search queries | Same retrieved pages | hit@1 | hit@5 | all evidence @5 | correct |
|---|---|---|---|---|---|---|
| page (32) | 32 / 32 | 32 / 32 | 86% → 86% | 100% → 100% | 71% → 71% | 54% → 54% |
| student (19) | 19 / 19 | 19 / 19 | 41% → 41% | 59% → 59% | 24% → 24% | 18% → 18% |

- **Nothing moved, as expected**: no dev question asks about another block, and for the eval's Year 2 Block B dates the
  calendar gives the same week the page did. The check confirms the new wiring changes nothing it should not.
- **Median time rose 0.5-0.8 s, but not because of this change**: the new code takes under 2 ms per question, and the
  answer-generation step, whose prompts were identical, got 0.3 s slower as well. Run-to-run machine variation.
- **The gain is not measurable on this eval set.** "What do we have next block" and other blocks' weeks are covered by
  unit tests (including directional ones: changing the block must change the filter). Measuring it end to end needs
  the behavioural suite of step 3.

## Phase 3, step 3: behavioural suite, before and after step 4

The normal eval asks its student questions as Year 2 Block B on two November dates, so it could not show the step 4
gain. `evals/behavioral.py` asks template questions as a student of each of the 10 segments (Year 1-2 Blocks A-D,
Year 3 Semesters 1-2), on Tuesday of week 1, Tuesday of week 3, Thursday of the last teaching week and the Wednesday
of every break, in the CheckList style (Ribeiro et al., ACL 2020):
- **MFT** (minimum functionality): "which week of the block are we in?" (90), "what are the dates of week N?" (20),
  "when does the next block start?" (7, only where that block is in this year's calendar). Exact match: the first
  week number, or the first dates, in the answer; in a break the answer must say there is no teaching.
- **DIR** (directional): "what do we have next block?" / "what did we do last block?" (18): the top search result
  must be a page of that other block.
- **INV** (invariance): the two wordings of the week question (45 pairs) must give the same week.

Gold answers are computed from `calendar.yaml` by the suite's own code, not the app's resolver. Same default config
for both runs (hybrid + ColBERT, 30 candidates, rewrite v2); "before" is `main` with step 2 only.

| Family | Before step 4 | After step 4 |
|---|---|---|
| Which week: teaching days | 13 / 60 | **60 / 60** |
| Which week: breaks | 0 / 30 | 12 / 30 |
| Dates of week N | 1 / 20 | 6 / 20 |
| Next block starts | 0 / 7 | 1 / 7 |
| DIR next block (top result) | 0 / 9 | 2 / 9 |
| DIR last block (top result) | 0 / 9 | 0 / 9 |
| INV: both wordings agree | 14 / 45 | 35 / 45 |
| **All cases** | **14 / 135 (10%)** | **81 / 135 (60%)** |

Per segment (all families): Year 1 A-D 8 / 7 / 8 / 8% → 75 / 40 / 54 / 50%; Year 2 A-D 15 / **33** / 8 / 8% →
54 / 53 / 54 / 58%; Year 3 Semester 1-2 6 / 0% → 77 / 85%. Before, Year 2 Block B was the only segment above 15%:
it was the one block page whose timeline the old week lookup could read.

What the failures say (read on the answers, all segments):
- **The week number is solved by the student line**: with the calendar's week in the prompt, the model repeats it
  every time. Without it, it guessed (and gave different weeks for the two wordings).
- **Breaks**: the prompt says "This week is the Christmas holiday", yet in 18 of 30 cases the model still names a week
  number. An 8B model does not reliably follow a negative fact; a calendar route should answer this in code.
- **Dates of other weeks**: only the current week's dates are in the prompt. The model either says it does not know
  (the last week of every block) or subtracts days itself and is off by one (8-12 September for 7-11 September).
  Exactly the date arithmetic the design moves into code.
- **Next / last block**: the filter now lets the right block's pages through (some target-block page is in the top 5
  for 5 of 18, was 0), but it also keeps the shared Study Content and General pages, and for a vague question like
  "what do we have next block?" those rank first. The fix is general, not per question: an overview question about a
  resolved block should search that block's own pages (and its year/block words), not the shared ones.

## Phase 3: a larger answering model (BUas LLM service) on the behavioural suite

BUas offers students an LLM service with an OpenAI-compatible API (on its own servers). `LLM_BACKEND=buas` sends the
answer and query-rewrite calls there; embeddings, reranking and the search index stay local. Same suite, same day,
step 4 code; the only change is the answering model: local `qwen3:8b` (4-bit) against `qwen3.8-27b` on the service
(the only chat model the account offered that day).

Scored as before (exact match) and, because a wrong date costs a student more than "I don't know", also split into
right / wrong / abstained for the 117 cases with an answer to read (the CRAG score: +1 right, -1 wrong, 0 abstained):

| | Exact match (135) | Right | Wrong | Abstained | CRAG score |
|---|---|---|---|---|---|
| before step 4, `qwen3:8b` | 14 (10%) | 14 | 83 | 20 | -0.59 |
| step 4, `qwen3:8b` | 81 (60%) | 79 | 28 | 10 | +0.44 |
| step 4, `qwen3.8-27b` | 71 (53%) | 68 | **5** | 44 | **+0.54** |

| Family (right / wrong / abstained) | `qwen3:8b` | `qwen3.8-27b` |
|---|---|---|
| Which week, teaching days (60) | 60 / 0 / 0 | 60 / 0 / 0 |
| Which week, breaks (30) | 12 / 17 / 1 | 7 / 5 / 18 |
| Dates of week N (20) | 6 / 6 / 8 | 1 / 0 / 19 |
| Next block starts (7) | 1 / 5 / 1 | 0 / 0 / 7 |
| DIR next + last block, top result (18) | 2 | 3 |

- **The larger model is more honest, not more knowing.** It invents almost no week numbers or dates (5 wrong against
  28), but the facts it would need are still not in its prompt, so it abstains instead. On the questions where the
  answer IS in the prompt (the current week), both are perfect.
- **It ignores the holiday line.** The student line says "This week is the Christmas holiday", yet the 27B model
  answers "the context does not contain a calendar". The system prompt tells the model to use ONLY the numbered
  passages, and the larger model follows that rule more strictly; the student line is not a numbered passage. A
  general prompt fix (the student line counts as a source) is its own experiment, measured on both models.
- **Search changed too**: query rewriting also uses the answering LLM, so only 15 of 135 cases retrieved the same top 5
  pages. "Next / last block" is still a search problem (2 → 3 of 18), not a model problem.
- Model choice: not changed yet. The 27B model is the safer one (fewest wrong answers); the 8B scores higher on exact
  match because it guesses, and sometimes guesses right.

### Prompt fix tried: the Student line as a source (`STUDENT_LINE_AS_SOURCE=1`) - not adopted

The system prompt now optionally says the calendar-based Student line is a source too, including "this week is a
holiday or study week" (no citation needed). Measured on the 27B model (same suite):

| `qwen3.8-27b` (117 cases with an answer to read) | Right | Wrong | Abstained | CRAG score |
|---|---|---|---|---|
| prompt as before | 68 | **5** | 44 | **+0.54** |
| Student line as a source | 72 | 13 | 32 | +0.50 |
| breaks only (30): before → with the fix | 7 → 11 | 5 → 10 | 18 → 9 | |

- The model became willing to answer in holidays, not accurate: of 12 abstentions it gave up, about 4 became right and
  8 became wrong (e.g. "week 8" in the study week). Wrong answers are what this project minimises, so the switch stays
  off. A prompt cannot make a model reliably follow a negative fact ("no teaching this week"); the calendar route
  (step 6) answers "which week / is it a holiday" in code instead.
- Model decision, by a rule set before the run (the 27B must beat the local 8B on the CRAG score and give no more wrong
  answers): the 27B model wins with the prompt as before (+0.54 vs +0.44, 5 vs 28 wrong). The same test on the local 8B
  was skipped. Before it becomes the default, it still has to pass the normal dev eval, graded by Claude.

## Phase 3: the answering model on the development split, graded blind by Claude

The 27B model passed the behavioural suite (above); this checks that it is not worse on everything else (rules,
how-tos, course content). Development split, default retrieval, answers from local `qwen3:8b` (the step 4 run) and
from `qwen3.8-27b` on the BUas service. All 102 answers were mixed, given random ids and graded blind by Claude
subagents with rubric v1.2 (8 batches, each grader saw only its own batch); then mapped back.

| Development split | Page (32) 8B → 27B | Student (19) 8B → 27B | Both (51): 27B better / worse, McNemar |
|---|---|---|---|
| Correct | 25 → 27 | 6 → 6 | 3 / 1, p = 0.63 |
| Not wrong (correct or partial) | 31 → 31 | 11 → 13 | 3 / 1, p = 0.63 |
| **Faithful** (every claim in the chunks or Student line) | 27 → **32** | 10 → **16** | **12 / 1, p = 0.003** |
| Citations ok (answered questions) | 83% → 100% | 44% → 85% | |
| Unanswerable correctly refused | 3/4 → 4/4 | 2/2 → 2/2 | |
| Right page ranked first / in top 5 | same | 41% → 35% / 59% → 65% | query rewriting uses the LLM too |
| Median time per answer | 4.2 → 4.6 s | 4.5 → 5.0 s | |

- **Decision: the BUas `qwen3.8-27b` is the default** (`LLM_BACKEND=buas`). It is as often correct, and its answers are
  far more often fully supported by their sources: the only difference here with p < 0.05. In the behavioural suite
  it gave 5 wrong dates/weeks against 28. Cost: about 0.4 s more per answer, and it needs the BUas service (campus or
  VPN); `LLM_BACKEND=ollama` keeps the fully local setup.
- **The old local judge is confirmed unreliable**: on the 8B answers it agreed with Claude on 68% (page, kappa 0.33)
  and 59% (student, kappa 0.41) of labels. From Phase 3 on, Claude grades (`grade_packs.py`, `score.py`); the local judge was later removed (its code is in commit 7025176).
- Student-style answers are still mostly not correct (6 of 19 for both models): those are retrieval and schedule
  problems (the calendar route, step 6), not model problems.

## Phase 3: questions about another block ("next block", "Year 1 Block C") - nothing adopted yet

The resolver turns "what do we have next block?" into the right block, but the search filter keeps the shared pages
(no year/block) next to it, and for a vague question those rank first: in the behavioural suite the top result was a
page of the target block for 3 of 18 next/last block cases (`buas_qwen38_27b`). Three fixes were measured; none is the
default. `SCOPE_MODE=filter` (today's search) stays.

### 1. Block-only search (a hard filter for block questions) - reverted

Questions that name a block or say next / last block searched only that block's own pages, and the block's name was
added to the queries (`block_only` runs, same day as the baselines):

| | Before | Block-only |
|---|---|---|
| Suite: next / last block, top result from the block (18) | 3 | 18 |
| Suite: all other families (117) | 68 | 68 |
| Dev page (32): hit@1 / hit@5 / all evidence @5 | 86% / 100% / 71% | identical |
| Dev student (19): hit@1 / hit@5 / all evidence @5 | 35% / 65% / 24% | identical |

- **18 / 18 is true by construction**: the test checks that the top page is from the target block, and the rule let
  no other page in. The dev set could not show the cost either: its 4 questions that name a block all have the answer
  on the block's own page.
- **The cost, measured below with counter-examples**: a bonus strong enough to act like this filter leaves 0 of 24
  shared-page answers in the top 5. And it was one more rule for one kind of question.

### 2. One mechanism for every question: the scope as a bonus, tuned offline

The scope is what the filter already resolves (the asker's year/block, a block the question names, "next block").
`SCOPE_MODE=boost` adds a search over the scope's own pages, merges, reranks, scales the scores 0-1 per question and adds
`SCOPE_BOOST_BLOCK` / `SCOPE_BOOST_YEAR` to pages in the scope; shared pages get no bonus and no penalty.
`scope_eval.py` saves each case's reranked candidates once (both modes), then scores every weight pair in seconds.

Case sets: dev page questions **without** an asker context (the simulated year is the answer page's year, so a year
bonus would win by construction), dev student questions with their context, the suite's 18 next / last block cases,
and **counter-examples**: every dev question answered by a shared page, asked with a block in front
("Year 1 Block C: <question>", rotating over the 10 segments). Rule, fixed before the first run: among weights whose
hit@5 on page, student and counter-examples is at least today's, the most hits (hit@1 + hit@5 over all four sets);
ties -> smaller weights; then one check on the held-out test split with those weights.

| Dev (hit@1 / hit@5) | Page (28) | Student (17) | Next/last block (18) | Counter-examples (24) |
|---|---|---|---|---|
| Today (`filter`) | 24 / 28 | 6 / 11 | 3 / 4 | 19 / 22 |
| a) everything + scope's pages, best total (0.2 / 0.2) | 24 / 28 | 15 / 16 | 17 / 18 | 11 / **16** |
| a) block bonus >= 1 (acts like the block-only filter) | 24 / 28 | 17 / 17 | 18 / 18 | **0 / 0** |
| b) today's search + scope's pages, no bonus (rule's choice) | 24 / 28 | 7 / **14** | 10 / **18** | 17 / 22 |
| b) block bonus 0.3, year 0.05 (most hits, fails the rule) | 24 / 28 | 16 / 16 | 17 / 18 | 12 / 19 |

- **a) searching everything** (no year filter) failed the rule at every weight: other years' pages crowd in (a Year 2
  student got Year 3 pages on top), and every weight that lifts next / last block questions buries shared-page answers.
- **b) keeping today's filtered search and adding one over the scope's own pages**: the rule chose **no bonus**. The
  gain comes from the extra search alone (the block's pages become candidates); any bonus above 0.05 trades
  shared-page answers for block questions, in about equal numbers. A single scope weight cannot tell "a question about
  Block C" from "a question that mentions Block C but is answered by a general page".

**Held-out test split**, b) with no bonus, scored once (totals only):

| Test (hit@1 / hit@5) | Page (26) | Student (13) | Next/last block* (18) | Counter-examples (21) |
|---|---|---|---|---|
| Today (`filter`) | 18 / 25 | 6 / 9 | 3 / 4 | 17 / **20** |
| b) today's search + scope's pages | 18 / 25 | 9 / 12 | 10 / 18 | 16 / **19** |

\*The same template cases as on dev, so not held out.

- **Not adopted, by the rule**: one shared-page answer left the top 5 on the test split. The student gain (9 -> 12 of 13
  in the top 5) repeats on test, so the extra search is promising, but the rule was set before the run and is not
  changed after seeing the result.
- **What would separate the two cases is the question's intent, not its scope**: whether it asks about the block
  itself or only mentions it. That points to a learned signal (a reranker fine-tuned on our own question -> page pairs,
  or a question-type field in one query plan), measured on these same counter-examples, rather than another rule.

## Phase 3 step 6: calendar questions answered from the calendar (`CALENDAR_FACTS=1`)

Calendar questions failed because the facts were in `calendar.yaml` but only today's week reached the model (the
Student line). Code now finds the time and block words in the question with the resolver (week N, next / last week,
a date, tomorrow, a weekday, next / last block or semester, a named block) and adds the matching calendar facts to the
prompt as a "Calendar" section: today's week or break, that week's dates, whether a day is a break or a closed day,
a block's start, end, breaks and closed days. The model still writes the answer; the prompt counts the Calendar lines
as a source (no citation needed). Chosen with the student over answering in code: one mechanism for every question,
also mixed ones ("what is due in week 3?"), and no router that has to decide what counts as "only a calendar question".

**Adoption rule, fixed before the first run** (agreed with the student, not changed after):
1. Behavioural suite, `qwen3.8-27b`: total wrong answers no more than before (5), no family gets more wrong answers or
   fewer right ones, and the CRAG score goes up. Right / wrong / abstained as in the table above: a case that fails
   is "wrong" when the answer names a week (week family) or a date (date families), else "abstained"
   (`behavioral.py` `outcome`; it reproduces every earlier row exactly).
2. Development split, page and student sets (`--user-year simulated`): right page first and in the top 5 not lower,
   and Claude's blind grading (rubric v1.2, the Calendar lines count as context like the Student line) gives no fewer
   correct and no more wrong answers than the baseline. A tie passes.
Before and after are run on the same day, same code, switch off then on.

### Result: not adopted by the rule (the student dev set lost one correct answer); switched on by decision

Same code, same day, switch off then on (`cal_off` / `cal_on`, `dev_cal_off_*` / `dev_cal_on_*`); answering model
`qwen3.8-27b`. The "off" suite run reproduced the earlier baseline exactly (68 / 5 / 44).

| Behavioural suite, right / wrong / abstained | Off | On |
|---|---|---|
| Which week, teaching days (60) | 60 / 0 / 0 | 60 / 0 / 0 |
| Which week, breaks (30) | 7 / 5 / 18 | **30 / 0 / 0** |
| Dates of week N (20) | 1 / 0 / 19 | **20 / 0 / 0** |
| Next block starts (7) | 0 / 0 / 7 | **7 / 0 / 0** |
| **Total (117), CRAG score** | 68 / 5 / 44, +0.54 | **117 / 0 / 0, +1.00** |
| DIR next + last block, top result (18) | 3 | 3 (retrieval is unchanged by design) |
| Held-out sanity set, other wordings (13; the one-off script `calendar_sanity.py` is in commit 0e2becb) | 1 / 4 / 8 | **13 / 0 / 0** |

| Development split (Claude, blind, rubric v1.2; 102 answers mixed) | Page (32) off → on | Student (19) off → on |
|---|---|---|
| Right page first / in top 5 | 24 / 28 → 24 / 28 (same top 5 for all 32) | 6 / 11 → 6 / 11 (same top 5 for all 19) |
| Correct / partial / wrong (answerable) | 23 / 4 / 1 → 23 / 4 / 1 | 4 / 6 / 7 → **3** / 7 / 7 |
| Faithful | 32 → 32 | 17 → 15 |
| Unanswerable correctly refused | 4/4 → 4/4 | 2/2 → 2/2 |
| Median time per answer | 4.8 → 5.0 s | 5.1 → 4.9 s |

- **Calendar questions are solved**: every break, week-dates and next-block answer in the suite was read by Claude as
  well as scored by code, and all are right (a holiday gets "no week number", not a guessed week). The sanity set's
  13 differently worded questions, two with no time words at all, are all right too.
- **The rule fails on one dev question**, so the default stays off. Student set: one answer better (s12, wrong ->
  partial), one worse (s27, correct -> wrong; McNemar p = 1.0). s27 ("how long is the presentation") had no calendar
  reference; with the facts the model listed other courses' presentation lengths next to its own block's instead of
  only its block's. Three answers lost "faithful" (s06, s10, s27) and one gained it (s32: it no longer mixed up the
  student's block); only s06's unsupported claim uses calendar dates (it guessed this week's feedback days).
- Whether that is noise or a real cost of ~100 extra words in every prompt cannot be told from one run: the same
  27B setup gave 6 correct on this set in an earlier run and 4 today with no change. The rule was set before the run
  and is not changed after seeing it.
- Side effects seen in the answers: the model often cites the facts as "[Calendar]" (the prompt says no citation
  is needed); and for "when do Block B lectures begin?" (sanity case 13) the calendar's week start (Mon 9 Nov) won
  over a course page that may give the first lecture day; the sanity set's own gold followed the calendar.
- What would be measurable next, as its own experiment with a rule set beforehand: facts only when the question has
  a time or block reference or today is not a teaching day (s27 would then get none), or repeated runs to measure the
  dev set's run-to-run noise.

**Decision (the student, after seeing the result): `CALENDAR_FACTS` is on by default**, knowing it failed the rule
set beforehand. The trade accepted: every calendar question in the suite and the sanity set right (117/117 and 13/13,
was 68 and 1), against one student dev answer worse (s27, which has no calendar reference) and two fewer faithful
student answers, possibly run-to-run noise. `CALENDAR_FACTS=0` is the setting before.

## Phase 3: generated questions are much easier than real ones (a finding; nothing trained)

To fine-tune the reranker on this site, Claude subagents wrote 4,115 questions for 1,261 chunks in student styles
(specific, vague, "next / last block", "our project", block mentioned but general), and a second, blind Claude
labeller kept 3,946 whose source chunk it picked among 16 (97% agreement). Before any training, today's pipeline was
run on them: the right page is in the top 5 for 93% (vague style: 89%), against 11 of 17 (65%) for the real student
dev questions. Writers who see the chunk reuse its words, so the questions are easy to find; training or tuning on
them would optimise the easy case. The fine-tune was not run: the simpler fixes for the measured problem (block
questions) were tried first, and the dataset stays on its branch (`claude/synthetic-dataset-396c6f`) with its builder.
Cost: about 4.7M Claude tokens and a 64-minute retrieval run.

## Phase 3: honest small-sample numbers, and grading behaviour

With 17-32 questions per set, one question moves a share by 3-6 points, and several decisions above came down to
+-1 question. Two tools make that visible (research and sources: session notes, `research-evals-next-steps.md`):

- **`compare.py a b`** compares two saved runs on the same questions: each run's share of right answers (Claude's
  grades) or right pages in the top 5 (`--metric hit5`) with a 95% interval, the questions only one run got right,
  McNemar's exact p-value and a bootstrap interval of the difference. At 17 questions a change needs about 6 wins and
  no losses to reach p < 0.05; about 150 paired questions would show a 10-point difference.
- **Behaviour grading** (rubric v1.3, section 5; `score.py`): for every answer, did it answer, ask back, say it doesn't
  know, or decline and redirect, and was that the right thing for the question? Reports over-refusal (a fair question
  declined), under-refusal (did what it should have declined) and a CRAG-style score (Yang et al. 2024: right +1,
  partial +0.5, abstained 0, wrong -1), so a wrong answer costs more than an honest "I don't know". Older questions get
  their expected behaviour from their sources (answer, or "I don't know" when there are none).

Applied to saved runs (Claude's blind grades, dev split; no new model runs):

| Comparison | Right: A -> B | Only A / only B right | McNemar p | B - A, 95% |
|---|---|---|---|---|
| Calendar facts off -> on, student (19) | 6 -> 5 | 1 / 0 | 1.0 | -16 to 0 points |
| Calendar facts off -> on, page (32) | 27 -> 27 | 0 / 0 | 1.0 | 0 |
| `qwen3:8b` -> `qwen3.8-27b`, student (19) | 6 -> 6 | 1 / 1 | 1.0 | -16 to +16 points |
| `qwen3:8b` -> `qwen3.8-27b`, page (32) | 25 -> 27 | 0 / 2 | 0.5 | 0 to +16 points |

The one lost answer that kept calendar facts off by the rule is indistinguishable from noise (p = 1.0), and so is
the 27B model's correctness gain; its faithfulness gain (12 better, 1 worse, p = 0.003, above) is the one difference
these sets can show. Adding questions is what would make the others decidable: this project has no users, so new
questions would have to be generated (written blind, from page titles only, since writers who see the page copy its
words) and reported apart from the real ones.

## Phase 3: heading path in chunk headers (`CHUNK_HEADINGS=1`)

Why: of the 13 student dev questions whose answer text did not reach the model, about 11 have their answer under a
heading (a week heading, a task heading, a section on rules) that the chunk does not carry: a chunk from the middle
of a section starts with only "Year 2 · Block B · <page title>". Only 1 of the 13 is a table problem. The change:
every chunk header also gets the headings in force where the chunk starts, read from the page's own markdown (code
blocks skipped), e.g. "Year 2 · Block B · <page title> › Task N: <task title> › Deliverables". Same 1500-character
chunks; only the header changes. 3,340 of 3,812 chunks get a path;
57 of 454 pages have no headings at all.

At 5M pages: computed in the chunking pass from the page itself (no model, the same cost per page); pages without
headings get none (at scale: a layout parser such as Docling, or an LLM-written context line only for those pages);
the before/after test runs on a sample index first, and the "page found but answer text missing" rate is the number
that shows this problem without reading pages.

Rule, fixed before the run: same day, same code; `run_eval.py` on the dev split, page and student sets, with the
current index and with a heading-path index in its own collections (`COLLECTION=adsai_chunks_clean_headings`).
Measure per answerable question (28 page + 17 student) whether ALL its answer phrases are in the 5 chunks the model
saw. Adopt only if (1) questions gained minus questions lost >= 3 over the 45, and (2) right page in the top 5 is not
lower on the page or the student set. Then once on the test split (26 + 13): gained >= lost, and right page in the
top 5 not lower; otherwise not adopted. McNemar p reported either way. Answer correctness (Claude, blind) only before
switching the default.

### Result: not adopted (no gain; one page lost from the top 5 in each set)

Same day, same code, same search queries in both runs (the query rewrite gave identical queries for every question),
so only the index differs (`dev_head_off_*` / `dev_head_on_*`). The heading index was checked: e.g. chunk 59 of a
block's task page now starts "... › Task N: <task title> › Deliverables".

| Dev | All answer text in the 5 chunks | Right page in the top 5 | Right page first |
|---|---|---|---|
| Page (28) | 20 -> 21 (1 gained, 0 lost) | 28 -> 27 | 24 -> 24 |
| Student (17) | 4 -> 4 (0 gained, 0 lost) | 11 -> 10 | 6 -> 6 |

- Net +1 question over 45 (the rule needs +3; McNemar p = 1.0), and the right page left the top 5 once in each set:
  both conditions fail, so the test split was not run and `CHUNK_HEADINGS` stays off.
- Of the 13 student questions it was meant for, none got its full answer text into the context; two lost part of it
  (s06 "when is my next feedback session" 0.5 -> 0, s20 "how do i submit task 5" 0.75 -> 0.25).
- What it rules out: the missing heading was a plausible cause (the answers sit under headings the chunks did not
  carry), but giving every chunk its heading path does not bring those answers into the top 5. The heading is a small
  part of a 1,500-character chunk's text and vectors; the timetable questions need one week's entries, which this
  does not make findable. The structured route (block schedules extracted once, looked up in code, like the calendar
  facts) is a different mechanism and the remaining candidate for those; nothing else here is planned for retrieval.

## Phase 4: the query side on LangChain (a rewrite, gated on identical results)

The chat models (`ChatOllama`, `ChatOpenAI` for the BUas server), the answer prompt (`ChatPromptTemplate`) and the
retriever (a `BaseRetriever` subclass around the existing hybrid search and ColBERT reranking) now use LangChain;
the calendar, student profile and resolver stay plain Python. Rule, fixed before the run: the dev split must give the
same results question by question as the last saved runs (`dev_cal_on_page`, `dev_cal_on_student`), or the old code
stays. Before the run, a test checked that the prompt messages and the BUas request body are unchanged.

| Dev (`dev_lc_*` vs `dev_cal_on_*`) | Same search queries | Same top-10 pages, in order | Same answer text |
|---|---|---|---|
| Page (32) | 32/32 | 32/32 | 32/32 |
| Student (19) | 19/19 | 19/19 | 19/19 |

Every answer is identical, so the Claude grades of the earlier runs hold unchanged; `compare.py --metric hit5` gives
0 wins, 0 losses on both sets. Adopted. It did not make the code smaller (the four query-side modules went from
349 to 388 lines): the pipeline's own parts (search over three Qdrant collections, ColBERT inside Qdrant, calendar
facts) are wrapped, not replaced. What it gives is LangChain's standard interfaces for the next retrieval steps.

## Phase 4: neighbour chunks in the context (`NEIGHBOURS=1`)

Why: of the 13 student dev questions whose full answer text does not reach the model, 5 have the right page in the
top 5 but the answer spread over 2-3 chunks, mostly next to each other on the page; the same holds for 7 of the 8
page-style questions with incomplete answer text. A simulation on saved results (adding the chunks next to each
hit) gave: full answer text page set 20 -> 24 of 28, student set 4 -> 6 of 17, at about 2.1x the context.

The change ("small-to-big", LangChain's parent-document idea, without a second index): search and rerank exactly as
before; then each of the 5 chunks the model sees grows into a passage with the chunk before and after it on the
same page (`NEIGHBOURS` = how many on each side). Hits next to each other on one page merge into one passage, the
200-character chunk overlap is removed, so no text is repeated; passages keep the order of their best hit, so there
are never more than 5 passages to cite. Built as a LangChain `BaseDocumentTransformer` after the retriever.

At 5M pages: a neighbour is a lookup by page id and chunk number (two payload indexes in Qdrant), one query per
question whatever the corpus size; no model, no re-index. The cost is prompt size (up to 3x the chunk text), so
latency and token cost are reported.

Rule, fixed before the run: same day, same code; `run_eval.py` on the dev split, page and student sets, with
`NEIGHBOURS=0` (the `dev_lc_*` runs of this phase, identical code path) and `NEIGHBOURS=1`. Per answerable question
(28 page + 17 student): are ALL its answer phrases in the text the model saw? Adopt only if (1) questions gained
minus questions lost >= 3 over the 45, (2) Claude's blind correctness grades: right answers gained >= lost over both
sets, and (3) answers with unsupported claims do not rise by more than 1 question. Then once on the test split
(26 + 13), totals only: gained >= lost on the answer-text measure and on correctness; otherwise not adopted.
McNemar p reported either way. Retrieval ranks (hit@5, MRR) cannot change: the same pages are found.

### Result on dev: all three conditions pass (test split next)

Same day, same code; `dev_lc_*` (`NEIGHBOURS=0`) vs `dev_nb1_*` (`NEIGHBOURS=1`). The same pages are retrieved in
both (hit@5 and MRR unchanged by construction); 42 of 51 answers changed. Claude graded both versions of every
changed answer blind (shuffled labels, each against the context that version saw, rubric v1.3); unchanged answers
count the same on both sides.

| Dev | All answer text in context | Right answers (changed questions) | Unsupported claims | Context (median chars) | Latency (median) |
|---|---|---|---|---|---|
| Page (32) | 20 -> 24 of 28 (4 gained, 0 lost) | | | 7,606 -> 13,562 | 3.6 -> 4.7 s |
| Student (19) | 4 -> 6 of 17 (2 gained, 0 lost) | | | 7,692 -> 13,515 | 3.5 -> 5.0 s |
| Both | +6 (needs >= 3), McNemar p = 0.031 | 26 -> 33 of 42: 7 gained, 0 lost, p = 0.016 | 3 -> 4 answers (limit: +1) | 1.8x | |

- The answer-text gain is exactly what the simulation on saved results predicted (20 -> 24, 4 -> 6).
- Partial answers fell from 11 to 5: more answers now contain every key fact.
- The cost of more context: in the two answers that became unfaithful, the old version said "I don't know" and the
  new one, with more text in front of it, attempted an answer and got it wrong (a date misread from the right
  passage; unrelated pages used as support). Both were wrong before as well. Bad citations 3 -> 5. Condition 3
  passes at its limit, so this is the thing to watch on the test split and in later work (a stricter "answer only
  from" check, or reranking passages, not just chunks).

### Result on test (run once, totals only): passes; adopted, `NEIGHBOURS=1` by default

Same day, same code; `test_nb0_*` vs `test_nb1_*` (a game was running on the PC during these runs, so the latency is
indicative only). The same pages were retrieved for all 44 questions; 37 answers changed, graded blind like on dev.

| Test | All answer text in context | Right answers (changed questions) | Unsupported claims | Bad citations |
|---|---|---|---|---|
| Page (30) | 19 -> 21 of 26 | | | |
| Student (14) | 4 -> 4 of 13 | | | |
| Both | 2 gained, 0 lost (needs gained >= lost) | 3 gained, 2 lost (needs gained >= lost), p = 1.0 | 2 -> 1 | 3 -> 1 |

Both test conditions hold, so the rule adopts it. The test effect is much smaller than on dev and not significant by
itself (p = 1.0); what the two splits share is the direction and the absence of harm: no question lost its answer
text in either split. The dev concern (more context makes the model attempt answers it used to decline) did not show
on test (unsupported claims 2 -> 1). The student test questions gained nothing in answer text: their misses are
pages not found or timetable questions, which neighbours cannot fix.

## Phase 4: more eval questions, built the way it would scale (`golden_generated.jsonl`)

Why: with 17-32 questions per set, the next fixes (block timetables, about 5 student questions; HyDE, about 3) cannot
be told apart from noise, and 8 of 14 parts of the site had almost no questions.

How (`question_groups.py`, `question_packs.py`, `question_writer.md`, `question_labeller.md`), the way one would at
millions of documents, where nobody reads the corpus:
- **Group, then sample.** The unit is a section (chunk), not a page (one block page has 97 chunks, a short page one).
  Groups: segment (year / block, from metadata) x topic (spherical k-means on the 3,812 chunk vectors already in
  Qdrant, k = sqrt(n/2) = 44; no model, no GPU). 274 sections: at least 8 per segment, the rest in proportion to
  size, round-robin over topics, never two neighbouring sections; 70% dev, 30% test.
- **Write blind.** Claude writers saw per section only its place on the site (page title, the headings around and in
  it), an asker (year, block, a date inside that block) and a style (specific / vague / time / informal) and kind
  (85% answerable, 10% "I don't know", 5% decline), never the text.
- **Label separately.** Different Claude agents read the full page and wrote the expected behaviour, answer and
  evidence phrases; code checked that every phrase occurs exactly in its page (all 274 did).
- **Check the labels at scale.** A third agent labelled a random 40 independently: same behaviour 39/40, answer found
  in the same place 32/32. Questions the two disagree on are dropped (1). Result: 273 questions (187 dev, 86 test):
  231 answerable, 29 "I don't know", 13 decline, every year, block and topic covered.

### Realism: still far easier than real student questions

| Dev, today's pipeline | Right page in top 5 | Right page first | Full answer text in context | Median words |
|---|---|---|---|---|
| Real student questions (17) | 65% | 35% | 35% | 6 |
| Written from the page (28) | 100% | 86% | 86% | 18 |
| Generated blind from headings (158) | 92% | 79% | 74% | 15 |

Not hiding the page text was not enough: questions written from the headings are almost as easy as questions written
from the page (the earlier synthetic set, writers seeing the chunk: 93%). Every style is easy, vague included (93%),
in every part of the site (Year 1-2 blocks 87%, Year 3 95%, shared 94%). The headings carry exactly the rare words
search matches on; real questions are shorter (6 vs 15 words), often lack the right term, and sit in the hard cases
(timetables, dates, pages search misses). A word-overlap measure (share of question words found on the page) did not
separate the sets: long block pages contain almost every common word.

Use: a coverage and regression set (does a change break a year, a block, or start refusing fair questions), reported
apart from the real questions. It does not stand in for real students on difficulty: fixes for the hard cases are
judged on the real student questions, with this set as the "nothing else breaks" check. Next step for realism, if
needed: writers who see only the segment and a coarse topic, a length limit near real questions, and a quota of
date and timetable questions (now 9% vs about 27% in the real set).

## Phase 4: a search over the block's own pages, with or without an intent label (live check)

The problem (Phase 3): for a question about a block ("when is our demo?", "what do we have next block?") the shared
pages, which every year's search includes, often fill the top results before the block's own pages. An unmerged
Phase 3 branch tried an LLM label: "block" (the answer can differ per block or semester) or "general" (the same for
every student, even if a block is mentioned); a "block" question also gets a search over the scope's own pages, no
bonus. It was measured only offline, re-ranking saved candidates of the old pipeline (test: student questions with the
right page in the top 5 9 -> 11 of 13, shared-page answers kept 20 of 21). Its label prompt was written after reading
the dev failures, and the test numbers have been seen, so this check is not fully blind for the label.

This check is live, on today's pipeline (query expansion, hybrid search, ColBERT; `evals/block_search_eval.py`,
retrieval only), with three arms on the same queries: **off** (today), **label** (the intent label decides the extra
search; one more LLM call per scoped question) and **always** (every question with a scope gets the extra search; no
LLM call). The extra search over the block's own pages is general: at any corpus size it is one more filtered query
per search query, and the reranker decides the order (no bonus, nothing tuned). Case sets as in Phase 3: page (28),
student (17), counter (24: shared-page answers asked with a block in front), next/last block (18).

Rule, fixed before the run:
1. An arm passes on dev if page, student and counter each lose at most 1 hit@5 against off (one question is the
   noise level at 17-28 questions; Phase 3 asked for no loss at all, which a single question decided twice) and
   student + next/last block together gain at least 3 hit@5.
2. If both pass, "always" is chosen (no LLM call, simpler) unless "label" keeps at least 2 more counter hit@5.
3. The chosen arm runs once on test, totals only: page, student and counter lose at most 1 hit@5 each.
Then the answers: one dev `run_eval.py` per question set with the chosen arm, before/after numbers reported.


### Result on dev: both arms pass; the rule chooses "always" (test split next)

| Dev (hit@1 / hit@5) | Page (28) | Student (17) | Counter (24) | Next/last block (18) |
|---|---|---|---|---|
| Off (today) | 24 / 28 | 6 / 11 | 19 / 22 | 3 / 4 |
| Label (0.33 s median per label) | 24 / 28 | 7 / 14 | 19 / 22 | 10 / 18 |
| Always (no LLM call) | 24 / 28 | 7 / 14 | 17 / 22 | 10 / 18 |

- Student + next/last block: +17 hit@5 for both arms (rule: at least 3); no set loses a top-5 hit. The student gains are
  the time questions ("whats happening next week", "do i have any lectures tomorrow", "when is the next lecture we
  have"): the block's own page now reaches the top 5, where its week table is.
- The label and "always" find the same pages for every student and next/last block question. The label's only effect
  is on two counter questions ("Year 1 Block C: vpn?", "Year 1 Block D: keras backend"): labelled "general", their
  shared page stays first; with "always" it drops to the top 5 (hit@1 19 -> 17). Rule 2 counts top-5 hits (22 = 22),
  so "always" is chosen: one mechanism, no LLM call per question.

### Result on test (run once, totals only): passes; adopted, `BLOCK_SEARCH=1` by default

| Test (hit@1 / hit@5) | Page (26) | Student (13) | Counter (21) | Next/last block* (18) |
|---|---|---|---|---|
| Off | 18 / 25 | 6 / 9 | 17 / 20 | 3 / 4 |
| Always (the rule's choice) | 18 / 25 | 9 / 12 | 16 / 19 | 10 / 18 |
| Label (shown, not chosen) | 18 / 25 | 9 / 11 | 17 / 20 | 10 / 18 |

\*The same template cases as on dev, so not held out.

- "Always" passes rule 3: one counter question leaves the top 5 (20 -> 19), the tolerance the rule allows. Under
  Phase 3's no-loss rule it would have failed by that one question; the tolerance was set before this run, for the
  reason given above, but it is the line that decides here.
- The label would have kept that shared-page answer and found one student question fewer; dev chose between the arms,
  so the test numbers do not reopen that choice.
- Adopted: `BLOCK_SEARCH=1`, no label, no bonus. Cost: one more filtered dense and BM25 query per search query for
  questions with a scope (a filter on indexed fields, so it stays cheap at any corpus size); the reranker sees the
  same 30 candidates. The label code (`intent.py`) is removed; it is in commit 63b0a1a.

### Answers with the block search (dev, after adoption)

`dev_nb1_*` (yesterday's default) vs `dev_bs1_*` (`BLOCK_SEARCH=1`), same code otherwise:

| Dev | Right page in top 5 | All answer text in context | "I don't know" answers | Answers changed |
|---|---|---|---|---|
| Page (32) | 28 -> 28 | 24 -> 24 | 4 -> 4 | 10 |
| Student (19) | 11 -> 14 | 6 -> 8 | 7 -> 6 | 11 |

Read on dev (not blind): three student questions go from "I don't know" or "nothing listed" to the right answer
("whats due this week", "whats happening next week", "when is the next lecture we have": the block page's week
table now reaches the model), one wrong answer becomes "I don't know" ("can i use html instead of pptx"), none get
worse. Watch: one right answer now ends with a stray "I don't know" ("presentation how long"). "do i have any
lectures tomorrow" still fails: the page is found, but the answer needs the week table read for one weekday, which
the block timetables step targets. The page set's changed answers were not graded (same pages, same answer text).

## Phase 4: the student questions relabelled by two blind labellers (`golden_student_v2.jsonl`)

Why: an independent review of the evals found that about a third of the 33 student labels could be argued with
(vague questions with one assumed reading, answers the site does not have), and that 31 of 33 had been approved in
bulk. One dev question is 5-6 points, so a wrong label can decide a result.

How (`evals/relabel.py`, instructions in `evals/relabel_labeller.md`): two labellers (Claude agents), each in its own
folder, never shown the old labels. Per question they get the asker (year, block, date: the app always knows them, so
the 10 questions without a context get the set's asker, Year 2 Block B on 24 Nov) and the calendar facts, search the
**whole site**, and choose a behaviour: `answer`, `clarify` (more than one reasonable reading for this asker: a good
reply lists the readings with their answers, or asks), `dont_know` or `decline`, with exact evidence phrases. Code
checks every phrase against its page and compares the two labellers: same behaviour and evidence at the same place.

| | Result |
|---|---|
| Valid labels (every phrase found exactly) | 33 / 33 and 33 / 33 |
| The two labellers agree | 33 / 33 (none to decide) |
| New behaviours | 26 answer, 4 clarify (3 dev, 1 test), 3 don't know, 0 decline |
| Answer pages changed from the old labels | 8 questions (an extra or another page) |

- The 4 `clarify` questions were all labelled with one assumed reading before ("presentation how long": the final
  presentation only; Journal Club talks are another).
- Limits: both labellers are the same model with the same instructions, so their mistakes can agree; 33 / 33 says
  the labels are consistent, not that they are right. Both flagged the same few as unsure (an answer inferred because
  no page says it directly; whether "next lecture" includes a kick-off session). A different model as second labeller
  would be a stronger check.
- From now on the student set is `golden_student_v2.jsonl` (the old labels are kept in each row under `old`).

## Phase 4: run-to-run noise of the pipeline (`evals/noise.py`)

Today's default setup (`main`), unchanged, run three times on dev (student questions with the new labels, page
questions):

| Dev, 3 runs | Right page in top 5 | All answer text in context | "I don't know" | Answer text identical in all 3 runs |
|---|---|---|---|---|
| Student (19) | 11 / 11 / 11 of 17 | 4 / 4 / 4 of 17 | 7 / 7 / 7 | 19 of 19 |
| Page (32) | 28 / 28 / 28 of 28 | 24 / 24 / 24 of 28 | 4 / 4 / 4 | 32 of 32 |

- The pipeline is deterministic: the same question gives the same search, the same context and the same answer, word
  for word (temperature 0 everywhere, the BUas model included). A difference between two runs is caused by the change,
  on these questions.
- So the earlier swing of the same setup (6, then 4 right answers) came from the grading, not from the pipeline: the
  grader is the noisy part, and is checked next (two independent graders on the same answers).
- What noise cannot show: whether a change that helps these 17-32 questions helps other questions. That is sample size,
  which only more (and harder) questions fix; the paired tests (`compare.py`) give the uncertainty meanwhile.

## Phase 4: two independent graders on the same answers (`evals/grade_packs.py`, rubric v1.4)

The 51 dev answers of the first noise run, graded by two Claude graders, each alone in its own folder, answers
shuffled; rubric v1.4 (a `clarify` reply may list the readings with their answers).

| Dev | Correct (grader 1 / 2) | Behaviour right | Same correctness | Same behaviour verdict |
|---|---|---|---|---|
| Student (19; 14 graded for correctness) | 5 / 5 of 14 | 9 / 9 of 19 | 13 of 14 (kappa 0.92) | 19 of 19 |
| Page (32; 28 graded for correctness) | 27 / 27 of 28 | 31 / 31 of 32 | 28 of 28 | 32 of 32 |

- The graders differ on one answer (partial vs wrong, a citation-style question answered with one exercise's two
  styles as the rule). Decided by the student: `partial` (the styles named are allowed; the rule "any consistent
  style" is missing), now a general rule in rubric v1.5. With the relabelled questions and rubric v1.4 the grading is consistent; the earlier poor
  agreement (kappa 0.33-0.57) was between a local 8B judge and Claude, on the old labels.
- Same limit as the labellers: two graders of the same model can share a blind spot; agreement shows consistency.
- `score.py` fixes found on the way: questions with correctness `n/a` (clarify, don't know) were counted in the
  "correct" share's denominator, and good "I don't know" answers were scored 0 under rubric v1.3+.
- Today's baseline on the fixed student set: 5 of 14 answerable questions right, 9 of 19 with the right behaviour;
  the 4 over-refusals ("I don't know" to a question the site answers) are the largest group of failures.

## Phase 6: one Qdrant collection, search and rerank in one query (gated on identical results)

Every chunk is now one point with its three vectors (meaning, BM25, ColBERT) instead of a point in each of three
collections, and a question is one Query API call: a meaning and a BM25 search per query (prefetch, 60 deep each),
RRF fusion into 30 candidates, ColBERT rescoring them, all under the year/block filter. The fusion moved from Python
into Qdrant; with k = 61 (Qdrant counts ranks from 0) it gives the same scores, checked by a test against the old
merge. Year, block and page type got payload indexes. Rule, fixed before the run: on the dev split, the same results
question by question as a same-day run of the old code (`c2_before_*`, old index) or the old code stays.

| Dev (`c2_after_*` vs `c2_before_*`) | Same search queries | Same top-10 pages, in order | Same context | Same answer text |
|---|---|---|---|---|
| Page (32) | 32/32 | 32/32 | 32/32 | 32/32 |
| Student (19) | 19/19 | 18/19 | 19/19 | 19/19 |

- The one difference is at ranks 6-7 of one student question, outside the 5 chunks the model reads. Cause, checked
  in general (no model run): chunks with exactly the same fused score (rank 4 in one list only, and rank 4 in another
  list only) are put in a different order by Python's sort and by Qdrant, so when such a tie falls on the 30th place
  a different last candidate gets reranked. On 100 test questions built from stored vectors the candidate pools
  differed in 2, both times only in chunks tied with the 30th. Neither order is more right. Filtered searches were
  exact in both versions (0 of 200 differed from an exact search): at this size Qdrant compares every chunk.
- Retrieval numbers are identical (page hit@5 100%, student 64.7%); every answer is the same text, so the Claude
  grades of earlier runs hold. Adopted.
- Speed, Qdrant only, old and new alternated on 120 questions under the same load: median 88 → 11 ms per question,
  p90 116 → 128 ms. The whole-answer times of these runs are not comparable to earlier ones: `localhost` cost 2 s per
  Qdrant call on this computer (the client tries IPv6 first; Docker publishes Qdrant on IPv4 127.0.0.1 only), which
  explains most of the retrieve step's medians here: 12.5 s with the old code (more calls per question), 4.3 s with the new.
  Fixed since: the default address is `http://127.0.0.1:6333`.
- Index: one reindex builds all three vectors in 12.6 minutes (3,812 chunks).

## Phase 7: time questions get the block page's week plan, dated by the calendar (`SCHEDULE_PASSAGE=1`)

Why: "whats due this week", "whats happening next week", "do i have any lectures tomorrow" and "when is the next
lecture" are answered by the student's own block page, in its week plan. But a search for those words finds other
pages that also say "week 1" or "DataLab", and the plan rarely reaches the model; on a fresh dev baseline 4 of these
questions got "I don't know" or "no information about week 3", and one got the wrong feedback week.

The change (`src/ragapp/schedule.py`, no model): for a question with a time word or a week/date reference, from a
student whose block is known, read the block page's plan by its structure: "Week N" headings, weekday headings with
their bullet points, and table rows with a `W<n>` cell (deadlines, exams, the timeline). Each entry gets its date
from calendar.yaml (the Monday of teaching week N plus the weekday), not from the page, so pages that write no dates
are dated too, and week 7 after the Christmas holiday is right. The model gets one passage before the searched ones:
the days from today to the Friday of the next teaching week, any week or date the question names, the block's key
dates from today on, and the teaching days the page lists nothing for ("nothing on Thursday" can then be said).
7 of the 10 block pages have a week plan; Year 2 Block D and the Year 3 semester pages give no passage.

At 5M pages: one page read per question (the page the student's block already names), no index change, no search.
What does not scale is the page format: it reads the forms these block pages share. A page in another form gives no
passage, and the answer is the same as without this.

Rule, fixed before the grades: same day, same code; dev split, `SCHEDULE_PASSAGE=0` (`sf_base_*`) vs `=1`
(`sf_after_*`). Adopt only if, by both blind Claude graders (rubric v1.5, one pack with both runs shuffled), right
behaviour gained >= lost and unfaithful answers do not rise by more than 1; then once on the test split, the same
test. The page set has no question with a block (the passage cannot fire): its 32 answers were checked to be the
same text, so it needs no grading.

### Result on dev: passes

| Dev student (19) | Right behaviour | Correct (of 14) | Unfaithful | Bad citations |
|---|---|---|---|---|
| Grader 1 | 14 -> 18 | 5 -> 9 | 6 -> 4 | 6 -> 4 |
| Grader 2 | 14 -> 18 | 4 -> 8 | 4 -> 2 | 4 -> 2 |

- 6 answers changed; 5 got better by both graders, none got worse (McNemar p = 0.125 on 4 vs 0: too few questions to
  be significant alone). The graders agree on every behaviour verdict and on 26 of 28 correctness grades (the other
  is the same unchanged answer, correct vs partial, in both runs).
- Fixed: s02 this week (nothing due, next deadline named), s04 next week (partial: the week 4 self-study is left
  out), s06 next feedback session (week 4, not January), s32 no lectures tomorrow, s33 the next lecture.
- Page set: 32 of 32 answers the same text.

### Result on test (run once): passes; adopted, `SCHEDULE_PASSAGE=1` by default

Same day, same code; `sf_test_base_student` vs `sf_test_after_student`, graded like on dev (the page test set has no
question with a block, so it was not run).

| Test student (14) | Right behaviour | Correct (of 12) | Unfaithful | Bad citations |
|---|---|---|---|---|
| Grader 1 | 10 -> 12 | 5 -> 6 | 2 -> 1 | 2 -> 1 |
| Grader 2 | 10 -> 12 | 5 -> 6 | 1 -> 0 | 1 -> 0 |

- 4 answers changed; 3 got better by both graders, none got worse (McNemar p = 1.0). The graders agree on all 28
  behaviour verdicts and all 24 correctness grades.
- s05 "how long do i still have for the kaggle": "Week 8, about 5 weeks" (a count that skips the Christmas holiday)
  became "Wed 13 Jan 2027 14:00, about 7 weeks": the calendar's date, not a week count. s01 "what do i have to do
  today" and s03 "which tasks do i have left" went from "I don't know" to partial answers: they name this week's
  tasks but leave out the self-study and the later tasks.
- What is left on time questions: the passage only covers today to the end of next week, so "which tasks do i have
  left" misses the later weeks, and answers still drop the self-study that is listed outside the day plans.
