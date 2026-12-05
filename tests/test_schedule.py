"""schedule.py: a block page's week plan read by its structure, dated by calendar.yaml, given for a time question.

The pages here are short copies of the forms the real block pages use (data/raw is not in git)."""

from datetime import date

import pytest

from ragapp import schedule
from ragapp.schedule import Entry, dated, read_schedule, schedule_lines, schedule_passage
from ragapp.student import StudentContext

# Year 2 Block B's own form: dated day headings, an Important Dates table and a timeline
Y2B = """### Timeline

W3 23.11–27.11 | Computer Vision | Tasks 4-5
W4 30.11–04.12 | Robotics & RL | Tasks 6-10
W1 W2 W3 W4 W5 W6 W7 W8

### Important Dates

W3 | Kaggle competition starts | Monday 23.11.26, 09:00
W8 | Kaggle deadline | Wednesday 13.01.27, 14:00

### Week 3

Monday (DataLab) [23.11.26]

- 09:15 Stand-up
- Journal Club, scheduled by your mentor

Wednesday (DataLab) [25.11.26]

- 09:15 Stand-up
- DataLab Tasks

Self-study

- Read the two papers

### Week 4

Some text about week 4.

Monday (DataLab) [30.11.26]

- 11:00-12:00 Robotics and RL Kick-off by Dean (Fe1.016)

Once you have completed the tasks, continue with earlier ones.

Wednesday (DataLab) [02.12.26]

- 11:00-12:00 Guest lecture

### Week 7

Monday (DataLab) [04.01.27]

- 09:15 Stand-up
"""

WED_25_NOV = StudentContext(date(2026, 11, 25), "Year2", "BlockB")  # week 3 of Year 2 Block B


def test_every_form_of_day_heading_the_block_pages_use_is_read():
    text = """### Week 2: Introduction to AI

#### Monday

- Intelligent Agents

Tuesday:

- DataLab I: Iteration 2

Wednesday - Datalab

- 9.15h - stand up with mentor

#### Thursday (DataLab I) tasks:

- 09:15 Stand-up
  - a sub-point

Friday is the day the presentations happen.

- not a day plan: the line above is a sentence
"""
    assert read_schedule(text) == [
        Entry(2, 0, "Intelligent Agents", "day"),
        Entry(2, 1, "DataLab I: Iteration 2", "day"),
        Entry(2, 2, "9.15h - stand up with mentor", "day"),
        Entry(2, 3, "09:15 Stand-up; a sub-point", "day"),
    ]


def test_a_day_s_plan_ends_at_the_first_line_that_is_not_a_bullet():
    week4 = [e for e in read_schedule(Y2B) if e.week == 4 and e.kind == "day"]
    assert [e.text for e in week4] == ["11:00-12:00 Robotics and RL Kick-off by Dean (Fe1.016)",
                                       "11:00-12:00 Guest lecture"]


def test_a_weekday_outside_any_week_is_not_a_day_plan():
    assert read_schedule("#### Monday\n\n- something\n") == []


def test_table_rows_that_name_a_week_belong_to_its_day_or_to_the_whole_week():
    rows = [e for e in read_schedule(Y2B) if e.kind == "row"]
    assert Entry(8, 2, "Kaggle deadline | Wednesday 13.01.27, 14:00", "row") in rows  # names a weekday: that day
    assert Entry(4, None, "30.11–04.12 | Robotics & RL | Tasks 6-10", "row") in rows  # the timeline: the week
    assert read_schedule("| Stats Exam | W7 Wednesday 10:00 |") == [Entry(7, 2, "Stats Exam | Wednesday 10:00", "row")]
    assert all("W1 W2" not in e.text for e in rows)  # a row of week labels with no table cells is not an entry


def test_the_dates_come_from_the_calendar_and_match_the_ones_the_page_writes_itself():
    """Week N's Monday from calendar.yaml, the weekday added; Year 2 Block B writes its own dates in brackets, which
    must agree (week 7 is after the Christmas holiday: a page-counted date would be two weeks off)."""
    days = [d.day for d in dated(read_schedule(Y2B), "Year2", "BlockB", WED_25_NOV.today) if d.kind == "day"]
    assert days == [date(2026, 11, 23), date(2026, 11, 25), date(2026, 11, 30), date(2026, 12, 2), date(2027, 1, 4)]


def test_tomorrow_gives_the_days_ahead_and_says_which_teaching_days_the_page_lists_nothing_for():
    lines = schedule_lines("do i have any lectures tomorrow", WED_25_NOV, Y2B)
    assert "Wed 25 Nov 2026 (week 3): 09:15 Stand-up; DataLab Tasks" in lines
    assert "Mon 30 Nov 2026 (week 4): 11:00-12:00 Robotics and RL Kick-off by Dean (Fe1.016)" in lines
    assert not any(line.startswith("Mon 23 Nov") for line in lines)  # before today, and not asked for
    assert lines[-1].startswith("Nothing listed on this page for: Thu 26 Nov 2026, Fri 27 Nov 2026, Tue 1 Dec 2026")


def test_this_week_includes_its_earlier_days_and_the_block_s_key_dates_from_today_on():
    lines = schedule_lines("whats due this week", StudentContext(date(2026, 11, 24), "Year2", "BlockB"), Y2B)
    assert "Mon 23 Nov 2026 (week 3): Kaggle competition starts | Monday 23.11.26, 09:00" in lines
    assert "Wed 13 Jan 2027 (week 8): Kaggle deadline | Wednesday 13.01.27, 14:00" in lines  # the next deadline
    assert lines.index("Week 3 (Mon 23 Nov 2026 - Fri 27 Nov 2026): 23.11–27.11 | Computer Vision | Tasks 4-5") == 0


def test_a_week_the_question_names_is_given_too():
    lines = schedule_lines("what do we do in week 7", WED_25_NOV, Y2B)
    assert "Mon 4 Jan 2027 (week 7): 09:15 Stand-up" in lines


@pytest.fixture
def block_page(monkeypatch):
    monkeypatch.setattr(schedule, "page_text", lambda doc_id: Y2B if doc_id == "Year2/BlockB" else "")
    monkeypatch.setattr(schedule, "live_collection", lambda: "test")
    monkeypatch.setattr(schedule, "_page_meta", lambda collection, doc_id, minute: ("BlockB", "https://x/Year2/BlockB/"))


def test_only_a_time_question_from_a_student_with_a_block_gets_the_passage(block_page):
    passage = schedule_passage("when is the next lecture", WED_25_NOV)
    assert passage["doc_id"] == "Year2/BlockB" and passage["source"] == "https://x/Year2/BlockB/"
    assert passage["text"].startswith("Year 2 Block B: the block page's schedule, by date (today is Wed 25 Nov 2026)")
    assert schedule_passage("how do i install the robot simulator", WED_25_NOV) is None  # not about time
    assert schedule_passage("whats due this week", StudentContext(date(2026, 11, 25), "Year2")) is None  # no block
    assert schedule_passage("whats due this week", None) is None


def test_a_page_without_a_week_plan_gives_no_passage(block_page):
    assert schedule_passage("whats due this week", StudentContext(date(2026, 11, 25), "Year2", "BlockD")) is None
