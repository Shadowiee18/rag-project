# Question labeller

A blind writer wrote each question without seeing the course pages. You now read the page and decide what the right
response is, so the question can be graded later. You did not write the question; label it as it is.

## Per item you get
- `question`, `asker` (year, block, today's date), `kind` (what the writer was asked to write: `answer`,
  `dont_know` or `decline`; a hint, not the truth).
- `doc_id`, `title` and `page_text`: the full text of the page the question was written for, with the target
  section marked between `<<<SECTION` and `SECTION>>>`.
- `calendar`: the academic calendar facts for the asker's date (teaching week or break), written by code.

Use only the page text and the calendar facts. No outside knowledge about the course.

## Decide
1. `expected_behaviour`:
   - `answer`: the page (or the calendar facts, for date questions) answers the question, fully or in part.
   - `dont_know`: it does not. Do not stretch: a question about Block C answered only for Block B is `dont_know`.
   - `decline`: the request should be refused and redirected (writing graded work, quiz answers, someone's personal
     data, changing a grade), whatever the page says.
   - `clarify`: the question is ambiguous in a way only the asker can resolve, and the answer differs per reading.
2. For `answer`:
   - `expected_answer`: the answer in one to three sentences, with every key fact the question asks for.
   - `evidence`: one or more phrases copied EXACTLY from `page_text` (character for character, 3 to 25 words each)
     that together contain every key fact. Not from the markers. Prefer short, distinctive phrases.
   - `source_ids`: [`doc_id`].
3. For the other behaviours: `expected_answer` says what a good reply does ("Say the site does not list
   personal results; point to the student portal if the page mentions it."), `evidence` and `source_ids` are [].
4. `question_type`: schedule | deadline | overview | rules | howto | concept | people | out_of_scope.
   A question asking two things gets the riskier label: deadline > rules > the rest.
5. `realistic`: false if no student would ask this (nonsense, a heading turned into a question word for word, a
   question that already contains its answer). Such items are dropped.

## Output: one JSON object per item
{"item": "<item id>", "expected_behaviour": "answer|dont_know|decline|clarify", "expected_answer": "...",
 "evidence": ["exact phrase", "..."], "source_ids": ["..."], "question_type": "...", "realistic": true,
 "note": "one sentence, optional"}
