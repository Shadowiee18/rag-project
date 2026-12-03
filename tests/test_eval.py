"""The eval's own scoring rules: refusal detection and the run summary (no Ollama needed)."""

import pytest

import run_eval


@pytest.mark.parametrize(
    "answer",
    [
        "I don't know",
        "I don’t know.",  # curly apostrophe, as LLMs often write it
        "I do not know",
        "The context does not say when the deadline is. I don't know [2].",
    ],
)
def test_refusal_is_detected_with_any_apostrophe(answer):
    assert run_eval.is_refusal(answer)


def test_an_answer_is_not_a_refusal():
    assert not run_eval.is_refusal("The deadline is Friday of week 5 [1].")


def _item():
    return {"id": "q1", "question": "when is it due", "expected_answer": "Friday", "source_ids": ["p1"], "split": "dev"}


def _fake_pipeline(monkeypatch, answer="It is due Friday [1]."):
    chunks = [{"doc_id": "p1", "text": "due Friday"}]
    out = {"answer": answer, "search_query": "q", "timing_s": {"rewrite": 0, "retrieve": 0, "generate": 0},
           "chunks": chunks, "context": chunks}
    monkeypatch.setattr(run_eval, "rag_answer", lambda *a, **kw: out)


def test_a_run_counts_retrieval_and_points_to_the_claude_grades(monkeypatch):
    _fake_pipeline(monkeypatch)
    results = [run_eval.evaluate_one(_item())]
    assert results[0]["hit_rank"] == 1 and "judge" not in results[0]
    answers = run_eval.answers_summary(results)["answers (answerable)"]
    assert "score.py" in answers["graded_by"] and answers["cites_sources"] == 1.0


def test_a_decline_is_not_scored_as_a_missing_i_dont_know():
    """A good decline ("ask the campus desk") is not "I don't know": declines are left to the rubric."""
    import run_eval

    rows = [{"source_ids": [], "expected_behaviour": "decline", "refused": False, "cites": False},
            {"source_ids": [], "expected_behaviour": "dont_know", "refused": True, "cites": False},
            {"source_ids": ["p"], "refused": False, "cites": True}]
    summary = run_eval.answers_summary(rows)
    assert summary["dont_know_said"] == 1.0
    assert summary["declines (graded by the rubric only)"] == 1


def test_a_run_with_no_answerable_question_has_no_retrieval_numbers_instead_of_crashing():
    """Nothing to rank or cite: those numbers are None (as dont_know_said without "I don't know" questions)."""
    rows = [{"source_ids": [], "expected_behaviour": "dont_know", "refused": True, "cites": False,
             "hit_rank": None, "all_sources_in_context": False, "latency_s": {"rewrite": 0, "retrieve": 0, "generate": 1}}]
    summary = run_eval.summarise(rows, "own")
    assert summary["retrieval"] is None and summary["answers (answerable)"] is None
    assert summary["dont_know_said"] == 1.0 and summary["answerable"] == 0


def test_score_leaves_na_out_of_correctness_and_counts_good_refusals():
    import score

    results = {"a": {"source_ids": ["p"]}, "c": {"source_ids": ["p"]}, "u": {"source_ids": []}}
    grades = {"a": {"correctness": "correct", "faithfulness": "faithful", "citations": "ok"},
              "c": {"correctness": "n/a", "faithfulness": "faithful", "citations": "ok", "behaviour_ok": True},
              "u": {"correctness": "n/a", "faithfulness": "faithful", "citations": "n/a", "behaviour_ok": True}}
    stats = score.judge_stats(grades, results)
    assert stats["correct"] == 1.0 and stats["graded for correctness"] == 1  # the clarify question is not in it
    assert stats["unanswerable handled right"] == 1.0
