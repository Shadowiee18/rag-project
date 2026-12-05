"""The student's block page as a schedule: what is on each day, dated by the academic calendar, as one passage.

Questions like "whats due this week" or "do i have lectures tomorrow" are answered by the block page's week plan,
but a search for those words finds other pages that say "week 1" or "DataLab", and the week plan rarely reaches the
model (evals/README.md, "Phase 7"). So for a time question this reads the plan of the student's own block page by
its structure and gives the model the days the question is about as one passage, next to the searched ones.

What the block pages share (7 of the 10 on 2026-12-05; Year 2 Block D and the Year 3 semester pages have no week
headings, so they give nothing here):
- a heading "Week N" (any level, "### Week 2: Introduction to AI", "### Week 2 - Literature, Ethics & Planning");
- under it, a line that is a weekday ("#### Monday", "Monday:", "Monday - Datalab", "Monday (DataLab) [30.11.26]"),
  followed by that day's bullet points;
- table rows that name a week: "W8 | Kaggle deadline | Wednesday 13.01.27, 14:00", "Stats Exam | W7 Wednesday 10:00",
  "W4 30.11-04.12 | Robotics & RL | Tasks 6-10" (a row that also names a weekday belongs to that day, else to the week).
The date of week N's Monday comes from calendar.yaml (resolver.teaching_weeks), not from the page, so pages that
write no dates are dated too; where Year 2 Block B writes its own dates, a test checks that the two agree.

Nothing here calls an LLM.
"""

import re
import time
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache

from qdrant_client.models import FieldCondition, Filter, MatchValue

from ragapp.calendar_facts import find_references
from ragapp.documents import readable
from ragapp.neighbours import VERSION_SECONDS, live_collection, page_text
from ragapp.resolver import BlockTarget, day_info, resolve_time, teaching_weeks, week_number
from ragapp.rewrite import TIME_WORDS
from ragapp.store import get_client
from ragapp.student import StudentContext

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
WEEK_HEADING = re.compile(r"^#{0,6}\s*week\s+(\d{1,2})\b", re.IGNORECASE)
# A weekday that is a heading, not a sentence: the day's name first, then at most a short label
DAY_HEADING = re.compile(r"^#{0,6}\s*(" + "|".join(DAYS) + r")\b(.{0,40})$", re.IGNORECASE)
BULLET = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+(\S.*)$")
WEEK_CELL = re.compile(r"^W(\d{1,2})\b\s*(.*)$")
WEEKDAY_WORD = re.compile(r"\b(" + "|".join(DAYS) + r")\b", re.IGNORECASE)


@dataclass(frozen=True)
class Entry:
    week: int
    weekday: int | None  # 0 = Monday; None: the week as a whole (a timeline row)
    text: str
    kind: str  # "day": a day's plan under a weekday heading; "row": a table row (a deadline, an exam, the timeline)


def read_schedule(text: str) -> list[Entry]:
    """Every day plan under a "Week N" heading, and every table row that names a week, in page order."""
    entries: list[Entry] = []
    week = None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if m := WEEK_HEADING.match(line):
            week = int(m.group(1))
        elif week is not None and (m := DAY_HEADING.match(line)) and not m.group(2).rstrip().endswith("."):
            items, j = [], i + 1
            while j < len(lines) and (not lines[j].strip() or BULLET.match(lines[j])):
                if bullet := BULLET.match(lines[j]):
                    items.append(bullet.group(1).strip())
                j += 1
            if items:
                entries.append(Entry(week, DAYS.index(m.group(1).lower()), "; ".join(items), "day"))
            i = j
            continue
        elif "|" in line and (row := _week_row(line)):
            entries.append(row)
        i += 1
    return entries


def _week_row(line: str) -> Entry | None:
    """A table row with a cell that starts with W<n>: the other cells (and the rest of that one) are the text."""
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    for n, cell in enumerate(cells):
        if m := WEEK_CELL.match(cell):
            rest = [c for c in cells[:n] + [m.group(2)] + cells[n + 1:] if c]
            if not rest:
                return None
            day = WEEKDAY_WORD.search(" ".join(rest))
            return Entry(int(m.group(1)), DAYS.index(day.group(1).lower()) if day else None, " | ".join(rest), "row")
    return None


# ---------------------------------------------------------------- the passage for one question


@dataclass(frozen=True)
class Dated:
    day: date        # the day, or the week's Monday for a week as a whole
    week: int
    whole_week: bool
    text: str
    kind: str


def dated(entries: list[Entry], year: str, block: str, today: date) -> list[Dated]:
    """The entries with their dates in the academic year of `today`; weeks the calendar does not have are left out."""
    weeks = teaching_weeks(BlockTarget(year, (block,)), today) or []
    out = []
    for e in entries:
        if 1 <= e.week <= len(weeks):
            monday = weeks[e.week - 1].monday
            day = monday if e.weekday is None else monday + timedelta(days=e.weekday)
            out.append(Dated(day, e.week, e.weekday is None, e.text, e.kind))
    return out


def is_time_question(question: str, ctx: StudentContext) -> bool:
    return bool(TIME_WORDS.search(question) or any(r.kind in ("week", "time") for r in find_references(question, ctx)))


def asked_days(question: str, ctx: StudentContext, weeks) -> tuple[date, date, list[tuple[date, date]]]:
    """From today to the Friday of the next teaching week ("this week", "tomorrow", "next ..."), and each week or
    day the question names ("week 8", "14 january")."""
    start = ctx.today
    upcoming = [w for w in weeks if w.monday + timedelta(days=4) >= start]
    end = (upcoming[1] if len(upcoming) > 1 else upcoming[0]).monday + timedelta(days=4) if upcoming else start
    named = []
    for ref in find_references(question, ctx):
        if ref.kind == "week" and 1 <= (n := week_number(ref.phrase)) <= len(weeks):
            named.append((weeks[n - 1].monday, weeks[n - 1].monday + timedelta(days=4)))
        elif ref.kind == "time" and (span := resolve_time(ref.phrase, ctx.today)):
            named.append((span.start, span.end))
    return start, end, named


def schedule_lines(question: str, ctx: StudentContext, text: str) -> list[str]:
    """The lines of the passage: the plan of the asked days and weeks, the dated rows from today on, and the
    weekdays of the asked weeks the page lists nothing for (so "nothing on Thursday" can be said)."""
    weeks = teaching_weeks(BlockTarget(ctx.year, (ctx.block,)), ctx.today) or []
    items = dated(read_schedule(text), ctx.year, ctx.block, ctx.today)
    if not weeks or not items:
        return []
    start, end, named = asked_days(question, ctx, weeks)
    spans = [(start, end), *named]

    def asked(day: date) -> bool:
        return any(a <= day <= b for a, b in spans)

    chosen = [d for d in items
              if asked(d.day) or (d.whole_week and any(asked(d.day + timedelta(days=k)) for k in range(5)))]
    key_dates = [d for d in items if d.kind == "row" and not d.whole_week and d.day >= ctx.today and d not in chosen]
    lines = []
    for d in sorted(chosen + key_dates, key=lambda d: (d.day, not d.whole_week)):
        if d.whole_week:
            lines.append(f"Week {d.week} ({_d(d.day)} - {_d(d.day + timedelta(days=4))}): {d.text}")
        else:
            lines.append(f"{_d(d.day)} (week {d.week}): {d.text}")
    planned_weeks = {d.week for d in items if d.kind == "day"}  # weeks the page plans day by day
    planned_days = {d.day for d in items if d.kind == "day"}
    week_of = {w.monday + timedelta(days=k): n for n, w in enumerate(weeks, start=1) for k in range(5)}
    days = sorted({a + timedelta(days=k) for a, b in spans for k in range((b - a).days + 1)})
    empty = [day for day in days if week_of.get(day) in planned_weeks and day not in planned_days
             and day_info(day, ctx.year).kind == "teaching"]
    if empty:
        lines.append("Nothing listed on this page for: " + ", ".join(_d(day) for day in empty) + ".")
    return lines


def schedule_passage(question: str, ctx: StudentContext | None) -> dict | None:
    """For a time question from a student whose block is known: one context passage from the block page, or None."""
    if not ctx or not ctx.year or not ctx.block or not is_time_question(question, ctx):
        return None
    doc_id = f"{ctx.year}/{ctx.block}"
    lines = schedule_lines(question, ctx, page_text(doc_id))
    if not lines:
        return None
    title, source = _page_meta(live_collection(), doc_id, int(time.monotonic() // VERSION_SECONDS))
    head = f"{readable(ctx.year)} {readable(ctx.block)}: the block page's schedule, by date (today is {_d(ctx.today)})"
    return {"doc_id": doc_id, "title": f"{title} (schedule)", "source": source, "score": 0.0, "chunk_indexes": [],
            "text": head + "\n" + "\n".join(f"- {line}" for line in lines)}


@lru_cache(maxsize=32)
def _page_meta(collection: str, doc_id: str, minute: int) -> tuple[str, str]:
    """The page's title and address, from one of its chunks in the index."""
    points, _ = get_client().scroll(collection_name=collection, limit=1, with_payload=["title", "source"],
                                    with_vectors=False,
                                    scroll_filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]))
    return (points[0].payload["title"], points[0].payload["source"]) if points else (doc_id, "")


def _d(day: date) -> str:
    return f"{day:%a} {day.day} {day:%b %Y}"
