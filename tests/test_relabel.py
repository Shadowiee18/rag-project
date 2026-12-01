"""evals/relabel.py: label checks and the agreement test (no labellers, no course data)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import relabel  # noqa: E402

PAGES = {"a": "x" * 1000 + "The talk is 15 minutes." + "y" * 1000, "b": "Journal Club: 10 minutes each."}


def label(behaviour, evidence=(), readings=()):
    return {"expected_behaviour": behaviour, "expected_answer": "...", "evidence": list(evidence), "readings": list(readings)}


def test_valid_answer_and_its_problems():
    good = label("answer", [{"doc_id": "a", "phrase": "The talk is 15 minutes."}])
    assert relabel.problems(good, PAGES) == []
    assert relabel.problems(label("answer"), PAGES) == ["answer without evidence"]
    assert "behaviour 'maybe'" in relabel.problems(label("maybe"), PAGES)
    wrong = label("answer", [{"doc_id": "a", "phrase": "The talk is 20 minutes."}])
    assert relabel.problems(wrong, PAGES)[0].startswith("phrase not in a")


def test_clarify_needs_two_readings_with_valid_evidence():
    one = label("clarify", readings=[{"reading": "r", "answer": "x", "evidence": []}])
    assert relabel.problems(one, PAGES) == ["clarify with fewer than 2 readings"]
    two = label("clarify", readings=[
        {"reading": "final", "answer": "15", "evidence": [{"doc_id": "a", "phrase": "15 minutes"}]},
        {"reading": "journal club", "answer": "10", "evidence": [{"doc_id": "b", "phrase": "10 minutes each"}]}])
    assert relabel.problems(two, PAGES) == []


def test_same_place_means_same_page_and_nearby_text():
    a = label("answer", [{"doc_id": "a", "phrase": "The talk is 15 minutes."}])
    near = label("answer", [{"doc_id": "a", "phrase": "15 minutes"}])
    other_page = label("answer", [{"doc_id": "b", "phrase": "10 minutes each"}])
    far = label("answer", [{"doc_id": "a", "phrase": "x" * 20}])  # the start of the page, 1,000 characters away
    assert relabel.same_place(a, near, PAGES)
    assert not relabel.same_place(a, other_page, PAGES)
    assert not relabel.same_place(a, far, PAGES)


def test_a_question_without_context_gets_the_sets_asker():
    assert relabel.asker_of({"user_context": None}) == relabel.DEFAULT_ASKER
    own = {"today": "2026-11-24", "year": "Year1", "block": "BlockC"}
    assert relabel.asker_of({"user_context": own}) == own
