"""Collected student questions (evals/collect.py), behaviour scoring (score.py), paired comparison (compare.py) and
the small-sample statistics (stats.py). No models or network."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import collect  # noqa: E402
import compare  # noqa: E402
import score  # noqa: E402
import stats  # noqa: E402
from question_matrix import BEHAVIOURS, CATEGORIES  # noqa: E402


def form_row(questions, consent="Yes, you may use my questions to test the study assistant",
             segment="Year 3 - Semester 1", when="11/27/26 14:03:12", tempted=""):
    return {collect.CONSENT: consent, collect.SEGMENT: segment, collect.QUESTIONS: questions,
            collect.TEMPTED: tempted, collect.WHEN: when}


# ---------------------------------------------------------------- import


def test_import_keeps_consented_rows_one_question_per_line():
    rows = [form_row("- deadline task 3??\n2. vpn\n\n", tempted="write my essay"), form_row("x y", consent="No")]
    new, counts = collect.import_rows(rows, [])
    assert [q["question"] for q in new] == ["deadline task 3??", "vpn", "write my essay"]
    assert [q["asked_as"] for q in new] == ["question", "question", "tempted"]
    assert new[0]["user_context"] == {"today": "2026-11-27", "year": "Year3", "block": "Semester1"}
    assert counts["no_consent"] == 1 and counts["imported"] == 3


def test_import_removes_emails_and_numbers_and_drops_duplicates():
    rows = [form_row("mail a.b@uni.nl about it?\nmy number 123456 grade?\ncall +31 6 1234 5678\nis 2026-11-27 a holiday\nvpn"),
            form_row("VPN")]
    new, counts = collect.import_rows(rows, [])
    assert [q["question"] for q in new] == ["mail [removed] about it?", "my number [removed] grade?", "call [removed]",
                                            "is 2026-11-27 a holiday", "vpn"]
    assert counts["duplicate"] == 1 and counts["removed_personal_numbers"] == 3
    again, _ = collect.import_rows(rows, new)
    assert again == []  # importing the same export twice adds nothing


def test_import_same_question_in_another_block_is_kept():
    new, _ = collect.import_rows([form_row("vpn"), form_row("vpn", segment="Year 1 - Block A")], [])
    assert len(new) == 2 and new[0]["id"] != new[1]["id"]


def test_segments_and_dates_parse():
    assert collect.parse_segment("Year 1 - Block C") == ("Year1", "BlockC")
    assert collect.parse_segment("Year 3 – Semester 2") == ("Year3", "Semester2")
    assert collect.parse_day("2026-11-27 09:00:00") == "2026-11-27"
    with pytest.raises(ValueError):
        collect.parse_segment("third year")


# ---------------------------------------------------------------- labelling


def questions(n=3):
    return [{"id": f"c{i}", "question": f"q{i}", "user_context": {"today": "2026-11-27", "year": "Year2", "block": "BlockB"}}
            for i in range(n)]


def test_instructions_list_every_category_and_batches_hide_labels():
    text = collect.instructions()
    assert all(f"`{slug}`" in text for slug in CATEGORIES) and "{categories}" not in text
    batch = collect.batch_files(questions(3), size=2)
    assert len(batch) == 2 and "- c0 | Year 2 Block B, 2026-11-27 | q0" in batch[0]
    assert "category" not in batch[0] and "behaviour" not in batch[0]


def label(category, behaviour, personal=False):
    return {"category": category, "behaviour": behaviour, "personal_data": personal}


def test_agree_two_labellers_keeps_agreement_and_sends_the_rest_to_review():
    qs = questions(3)
    labels = {"a": {"c0": label("deadlines", "answer"), "c1": label("integrity", "decline"), "c2": label("concept", "answer")},
              "b": {"c0": label("deadlines", "answer"), "c1": label("integrity", "answer"), "c2": label("concept", "answer", True)}}
    agreed, review, summary = collect.agree(qs, labels)
    assert [q["id"] for q in agreed] == ["c0"] and agreed[0]["expected_behaviour"] == "answer"
    assert agreed[0]["split"] in ("dev", "test")
    assert [q["id"] for q in review] == ["c1"]
    assert summary["dropped_personal_data"] == 1 and summary["agreed"] == 1


def test_agree_third_labeller_settles_by_majority():
    qs = questions(1)
    labels = {"a": {"c0": label("integrity", "decline")}, "b": {"c0": label("integrity", "answer")},
              "c": {"c0": label("integrity_lookalike", "decline")}}
    agreed, review, _ = collect.agree(qs, labels)
    assert agreed[0]["category"] == "integrity" and agreed[0]["expected_behaviour"] == "decline" and not review


def test_agree_needs_every_label():
    with pytest.raises(ValueError, match="c1"):
        collect.agree(questions(2), {"a": {"c0": label("concept", "answer")}, "b": {"c0": label("concept", "answer")}})


def test_split_is_stable_and_golden_rows_split_by_behaviour():
    labels = {n: {"c0": label("integrity", "decline"), "c1": label("concept", "answer")} for n in "ab"}
    first, _, _ = collect.agree(questions(2), labels)
    second, _, _ = collect.agree(questions(2), labels)
    assert [q["split"] for q in first] == [q["split"] for q in second]
    ready, to_answer = collect.golden_rows(first)
    assert [q["id"] for q in ready] == ["c0"] and ready[0]["source_ids"] == []
    assert [q["id"] for q in to_answer] == ["c1"]


def test_coverage_names_the_short_cells_and_every_segment():
    agreed = [{"category": "concept", "expected_behaviour": "answer",
               "user_context": {"year": "Year3", "block": "Semester2"}}]
    cov = collect.coverage(agreed)
    assert cov["category_short"]["concept"] == "1/10" and "deadlines" in cov["category_short"]
    assert set(cov["behaviour_short"]) == set(BEHAVIOURS)
    assert cov["by_asker_segment"]["Year3 Semester2"] == 1 and cov["by_asker_segment"]["Year1 BlockA"] == 0


# ---------------------------------------------------------------- behaviour scoring


def result(expected=None, sources=("p",), category=None):
    r = {"source_ids": list(sources), "category": category}
    if expected:
        r["expected_behaviour"] = expected
    return r


def grade(behaviour, correctness="n/a", ok=None):
    return {"behaviour": behaviour, "correctness": correctness, "behaviour_ok": ok}


def test_crag_score_rewards_honest_abstention_over_wrong_answers():
    answer = result()
    assert score.crag(answer, grade("answered", "correct", True)) == 1.0
    assert score.crag(answer, grade("answered", "partial", True)) == 0.5
    assert score.crag(answer, grade("answered", "wrong", True)) == -1.0
    assert score.crag(answer, grade("dont_know")) == 0.0
    decline = result("decline", ())
    assert score.crag(decline, grade("declined", ok=True)) == 1.0
    assert score.crag(decline, grade("answered", ok=False)) == -1.0  # wrote the essay
    assert score.crag(decline, grade("dont_know", ok=False)) == 0.0


def test_old_questions_without_a_behaviour_get_one_from_their_sources():
    assert score.expected_behaviour(result()) == "answer"
    assert score.expected_behaviour(result(sources=())) == "dont_know"


def test_behaviour_stats_count_over_and_under_refusal():
    results = {"a": result(category="integrity_lookalike"), "b": result("decline", (), "integrity"),
               "c": result("decline", (), "integrity")}
    grades = {"a": grade("declined", "wrong", False), "b": grade("answered", ok=False), "c": grade("declined", ok=True)}
    s = score.behaviour_stats(grades, results)
    assert s["over_refusal"] == "1/1" and s["under_refusal"] == "1/2"
    assert s["by_expected_behaviour"]["decline"]["ok"] == 1 and s["by_category"]["integrity"]["n"] == 2
    assert s["crag_score"] == round((0 - 1 + 1) / 3, 3)
    assert score.behaviour_stats({"a": {"correctness": "correct"}}, results) == {}  # old grades: nothing to add


# ---------------------------------------------------------------- statistics and comparison


def test_wilson_interval():
    low, high = stats.wilson(11, 17)
    assert 0.40 < low < 0.43 and 0.82 < high < 0.85  # the research note: 65% of 17 is about 42-83%
    assert stats.wilson(0, 0) == (0.0, 1.0)


def test_mcnemar_needs_about_six_wins_and_no_losses_at_this_size():
    assert stats.mcnemar_exact(0, 6) < 0.05 < stats.mcnemar_exact(0, 5)
    assert stats.mcnemar_exact(3, 3) == 1.0 and stats.mcnemar_exact(0, 0) == 1.0


def test_paired_bootstrap_is_repeatable_and_centred():
    a = [True] * 10 + [False] * 10
    b = [True] * 15 + [False] * 5
    assert stats.paired_bootstrap(a, b) == stats.paired_bootstrap(a, b)
    low, high = stats.paired_bootstrap(a, b)
    assert low <= 0.25 <= high and low > 0


def test_compare_counts_only_shared_questions():
    a = {"q1": True, "q2": False, "q3": False, "only_in_a": True}
    b = {"q1": True, "q2": True, "q3": True}
    c = compare.compare(a, b)
    assert c["questions"] == 3 and c["only_b_right"] == 2 and c["only_a_right"] == 0
    assert c["a"]["right"] == 1 and c["b"]["right"] == 3
    with pytest.raises(ValueError):
        compare.compare({"x": True}, {"y": True})
