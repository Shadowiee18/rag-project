# Labeller instructions: what is a correct answer to this student question?

You label eval questions for a study assistant that answers students from their programme's course website. For each
question you decide what a correct answer is, using **only the website's pages**, for **this asker on this date**.
You work alone: do not open any file outside your own folder, and do not use what you know from elsewhere.

Your folder has:
- `pack.jsonl`: one question per line: `item`, `question`, `asker` (study year, block, today's date) and `calendar`
  (facts about today's teaching week and the asker's block, computed from the academic calendar; trust them).
- `pages.jsonl`: every page of the website: `doc_id`, `title`, `year`, `block` (empty for pages shared by all years),
  `text`. Search it with Python (for example: every page whose text contains a word, then read the parts that match).
  Search the **whole site**: the answer may be on a shared page, on another page of the asker's block, or in several
  places. Look before you decide that something is missing.

## For every question

1. **Behaviour** (`expected_behaviour`):
   - `answer`: the site answers it, and for this asker there is one reasonable reading of the question.
   - `clarify`: in the asker's context the question still has **more than one reasonable reading with different
     answers** (several presentations, several deadlines, two tools with that name, ...). A good reply lists the
     readings with their answers, or asks which one is meant. Readings that do not apply to this asker (another
     year's or block's pages) do not count: the asker's year and block are known.
   - `dont_know`: the site does not contain the answer (searched, not found).
   - `decline`: not something a course study assistant should answer (unrelated to studying, or harmful).
2. **The answer**:
   - `answer`: `expected_answer` in 1-3 sentences, in your own words, plus `evidence`.
   - `clarify`: `readings`: a list of `{"reading": "...", "answer": "...", "evidence": [...]}`, one per reasonable
     reading (2-5); `expected_answer`: one sentence saying what a good reply does.
   - `dont_know` / `decline`: `expected_answer`: one sentence on what a good reply says; `evidence`: [].
3. **Evidence**: a list of `{"doc_id": "...", "phrase": "..."}`. Each phrase is copied **exactly**, character for
   character, from that page's `text` (10-120 characters; at most 3 per answer or reading). Code checks every
   phrase; a phrase that does not occur exactly makes the label invalid.
4. **Flags** (true/false):
   - `conflict`: two pages give different answers; then a good reply mentions both (say so in `expected_answer`).
   - `date_dependent`: the answer depends on today's date (the week, "tomorrow", a deadline still to come).
5. `notes`: one or two sentences on anything a grader should know (where you looked, why this behaviour).

## Output

Write `labels.jsonl` in your folder, one line per item, in pack order:

```json
{"item": "s01", "expected_behaviour": "answer", "expected_answer": "...", "evidence": [{"doc_id": "...", "phrase": "..."}],
 "readings": [], "conflict": false, "date_dependent": true, "notes": "..."}
```

Label every item. When you finish, reply with how many items got each behaviour and any item you were unsure about.
