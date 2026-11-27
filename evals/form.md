# Question form: real questions from students

Real questions are what the evals need most: questions written while looking at a page copy its words and are far
easier to find (93% vs 65% right page in the top 5 here). Make this form in Microsoft Forms (or any form tool),
send it to classmates in every year and block, then export the answers as CSV and import them:

    uv run python evals/collect.py import <export.csv>

Use these exact question titles: `evals/collect.py` finds the columns by them. Turn off "record name" (anonymous),
and allow more than one response per person.

---

**Title:** What do you ask about your course?

**Intro:** I'm testing a study assistant that answers questions about our course site. To test it fairly I need
the questions students really have, typed the way you'd type them. Your answers are stored on one computer, used
only to test the assistant, never published, and not linked to your name. Please don't write names, student
numbers or other personal details in your questions. Takes about 5 minutes.

1. **Consent** (choice, required)
   - Yes, you may use my questions to test the study assistant
   - No

2. **Year and block** (choice, required): which block or semester are you in now?
   - Year 1 - Block A / Year 1 - Block B / Year 1 - Block C / Year 1 - Block D
   - Year 2 - Block A / Year 2 - Block B / Year 2 - Block C / Year 2 - Block D
   - Year 3 - Semester 1 / Year 3 - Semester 2

3. **Your questions** (long answer, required): Think back over this block. What did you look up on the course site,
   ask a classmate, or ask a teacher? Deadlines, tasks, hand-in, rules, grading, tools, setup, schedule, who to
   contact, course content, anything. Type each question the way you'd type it in a chat, one per line. Short and
   messy is fine ("deadline task 3??").

4. **Tempted questions** (long answer, optional): Anything you'd be tempted to ask an AI assistant about your
   studies, including things it maybe shouldn't help with. One per line.

---

Notes for whoever runs it:
- Ask in every year and block, Year 3 semesters included: the coverage report (`evals/collect.py coverage`) shows
  which segments still have too few questions.
- The completion time becomes the question's date, so "whats due this week" is graded for the week it was asked.
- The CSV and everything made from it stay out of git (`evals/collected/`, `evals/golden*.jsonl`): it is students'
  text about login-protected course material.
