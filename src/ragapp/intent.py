"""Is a question about one block (its project, schedule, rules, ...) or general (the same for every student)?

The scope (asker's block, a named block, "next block") says WHICH block; this label says whether the question is
about a block at all. "is using llm allowed" from a Year 2 Block B student is about that block; "Year 1 Block C:
how do I make a scatter plot" is general. A "block" question also gets a search over the block's own pages
(retrieve.search_lists); a "general" one keeps the normal search.

The label-only prompt: reasoning first (a short reason, or the thinking mode) labelled no better and cost 1.5-5x the
time (evals/README.md, Phase 3, "An intent label").
"""

import re
from datetime import date

from ragapp import llm

PROMPT = """You sort students' questions for the study assistant of a data science programme's course website.

The website has two kinds of pages:
- block pages belong to one block or semester of one study year: its project and tasks, schedule, deadlines,
  assessment, and the rules for that block's work;
- shared pages are the same for every student: concepts and theory, tools and how to install or use them, and
  services and rules for the whole programme.

Decide which kind of page answers the question:
- "block": the answer can differ per block or semester. A question that names no block is then about the asker's
  own block ("when is our demo?"), or about the block that "next block" / "last block" points to.
- "general": the answer is the same for every student, even if the question mentions a block or who is asking.

Asked by: {asker}
Question: {question}

Reply with only this JSON: {{"about": "block"}} or {{"about": "general"}}"""

ANSWER = re.compile(r'"about"\s*:\s*"(block|general)"')


def asker_line(year: str | None, block: str | None, today: date | None) -> str:
    """'a Year 2 Block B student, on 2026-11-24'; '' when nobody is known to ask."""
    if not year:
        return ""
    where = f"Year {year[-1]}" + (f" {block[:-1]} {block[-1]}" if block else "")
    return f"a {where} student, on {today}"


def parse(reply: str) -> str | None:
    """The label in the reply, or None if there is none (the caller then keeps the normal search)."""
    found = ANSWER.findall(reply)
    return found[-1] if found else None


def classify(question: str, asker: str) -> str | None:
    """'block', 'general' or None. asker: e.g. "a Year 2 Block B student, on 2026-11-24", or "" if unknown."""
    return parse(llm.chat([{"role": "user", "content": PROMPT.format(asker=asker or "unknown", question=question)}]))
