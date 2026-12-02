from datetime import date

from ragapp.generate import QUESTION_TEMPLATE, prompt_inputs
from ragapp.student import find_week, nearest_year

# An invented timeline in the same format as a block page (not real course data).
TIMELINE = """## Project Timeline

Week | Self-Study | Project Task
W2 16.11–20.11 | Topic Alpha | Tasks 1-2
W5 07.12–11.12 | Topic Beta | All Tasks
x-mas |  |
W6 11.01–15.01 | N.A. | All Tasks
"""


def test_nearest_year_handles_new_year():
    assert nearest_year(4, 1, date(2026, 12, 20)) == date(2027, 1, 4)
    assert nearest_year(14, 12, date(2027, 1, 5)) == date(2026, 12, 14)


def test_find_week_inside_a_week():
    week = find_week(TIMELINE, date(2026, 11, 18))
    assert week["week"] == 2
    assert week["plan"] == "Topic Alpha | Tasks 1-2"


def test_find_week_after_new_year():
    assert find_week(TIMELINE, date(2027, 1, 13))["week"] == 6


def test_find_week_in_holiday_gap_is_none():
    assert find_week(TIMELINE, date(2026, 12, 28)) is None


def test_the_student_line_comes_right_before_the_question():
    inputs = prompt_inputs("whats due", [{"title": "T", "text": "x"}], student="Today is Tuesday 24 November 2026.")
    prompt = QUESTION_TEMPLATE.format(**inputs)
    assert prompt.endswith("Student: Today is Tuesday 24 November 2026.\n\nQuestion: whats due")
