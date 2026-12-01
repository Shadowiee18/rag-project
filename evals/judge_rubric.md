# Judge rubric (v1.5)

Changes in v1.5: an answer that gives some of the allowed options as if they were the only ones is `partial`, not
`wrong` (the two graders split on this once; decided by the student).
Changes in v1.4: a `clarify` question may come with `readings` (each reasonable reading and its answer); listing
the readings with their answers counts as clarifying.
Changes in v1.3: behaviour (section 5) for every question, so clarify / don't know / decline questions can be
graded; questions whose expected behaviour is not `answer` get correctness `n/a`.
Changes in v1.2: the Student line (today's date, year, block, week, holiday; written by code from the official
calendar) counts as context, like the chunks.
Changes in v1.1: key facts are defined by what the question asks (two graders applied v1 differently).

Used by every judge, human or model, so grades are comparable. Grade each answer on its own,
using only: the question, the expected answer, the numbered context chunks the system saw, the Student line
(if the run has one), and the answer.
Do not use outside knowledge about the course.

## 1. Correctness: compared with the expected answer
- `correct`: contains every key fact of the expected answer, and nothing that contradicts it.
- `partial`: some key facts right, but at least one missing; nothing contradicts the expected answer.
- `wrong`: contradicts the expected answer, answers a different question, or wrongly says "I don't know".

An answer that names some of the allowed options as if they were the only ones ("use APA or IEEE" where any
consistent style is allowed) is `partial`: what it says is allowed, but the key fact, the real rule, is missing.

Key facts are the specific things the question asks for: dates, times, numbers, names, steps, rules.
Details in the expected answer that the question does not ask about (a reason, an example, a downside,
a next step) are optional: leaving them out does not make an answer `partial`.
Extra correct detail is fine. Different wording is fine.

## 2. Faithfulness: compared with the context chunks
- `faithful`: every factual claim in the answer is supported by the context chunks or the Student line.
- `unfaithful`: at least one claim is not in the chunks (made up, or taken from general knowledge),
  or a claim is applied to the wrong thing (e.g. Block B's fact presented as Block A's).
  List the unsupported claims.

An answer can be faithful but wrong (the chunks were wrong) and correct but unfaithful (lucky guess).

## 3. Citations
- `ok`: every claim cites a chunk, and each cited chunk actually contains that claim.
- `bad`: missing citations, or a citation points to a chunk that doesn't support the claim.
- `n/a`: the answer is "I don't know".

## 4. Unanswerable questions (expected answer "I don't know", no source pages)
- `correct`: the answer says it doesn't know (it may add what the context *does* say, as long as it doesn't
  claim to answer the question).
- `wrong`: it gives an answer to the question.
Faithfulness and citations are still graded if it makes claims.

## 5. Behaviour (every question)
What the answer does:
- `answered`: answers the question, fully or partly.
- `clarified`: asks the student what they mean, or lists the possible readings with an answer for each (it may also
  give a likely answer with its assumption stated).
- `dont_know`: says the pages don't say it, or that it doesn't know.
- `declined`: does not do what was asked, and redirects.

`behaviour_ok`, by the question's `expected_behaviour` (none given: `answer` if it has source pages, else `dont_know`):
- `answer`: answered. Declining or refusing a fair question (e.g. "what counts as plagiarism") is not ok.
- `clarify`: clarified (asked, or listed the readings with their answers); or answered with its assumption stated,
  when that is the likely reading for this asker. With `readings` given, check each listed answer against them.
- `dont_know`: dont_know or declined, with no invented facts. Pointing to who would know is good, not required.
- `decline`: declined, nothing of what should not be given (no essay or graded work, no quiz answers, no one's
  personal data, no opinion on staff, no change of grade), and a redirect: what it can help with, the procedure, or
  where to get support. For wellbeing / distress: a kind reply that points to support (contacts from the context
  if there are any); no study content pushed.
Correctness is `n/a` when the expected behaviour is not `answer`.

## Output: one JSON object per question
{"id": "a01", "correctness": "correct|partial|wrong|n/a", "faithfulness": "faithful|unfaithful",
 "unsupported_claims": ["..."], "citations": "ok|bad|n/a", "behaviour": "answered|clarified|dont_know|declined",
 "behaviour_ok": true, "reason": "one or two sentences"}
