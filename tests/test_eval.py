"""The eval's own scoring rules: judge label parsing and refusal detection (no Ollama needed)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import run_eval  # noqa: E402


def fake_judge_reply(monkeypatch, text: str) -> None:
    reply = SimpleNamespace(message=SimpleNamespace(content=text))
    monkeypatch.setattr(run_eval.ollama, "chat", lambda **kwargs: reply)


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        ("CORRECT", "CORRECT"),
        ("correct.", "CORRECT"),
        ("PARTIAL", "PARTIAL"),
        ("Partially correct", "PARTIAL"),
        ("WRONG", "WRONG"),
        ("INCORRECT", "WRONG"),  # contains "CORRECT", but means wrong
        ("Incorrect.", "WRONG"),
        ("I am not sure", "WRONG"),  # no label at all
    ],
)
def test_judge_reads_the_label_as_a_whole_word(monkeypatch, reply, label):
    fake_judge_reply(monkeypatch, reply)
    assert run_eval.judge("q", "expected", "answer") == label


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


@pytest.mark.parametrize("answer", ["I don't know", "I don’t know.", " I do not know [1][3]. "])
def test_only_refusal_is_an_answer_with_nothing_else_in_it(answer):
    assert run_eval.only_refusal(answer)


def test_rejudge_regrades_a_saved_run_in_place(monkeypatch, tmp_path):
    import rejudge

    rows = [
        {"question": "q1", "expected_answer": "e", "answer": "It is Friday [1].", "source_ids": ["p"],
         "judge": "CORRECT", "refused": False, "cites": True},  # was misread: the judge said INCORRECT
        {"question": "q2", "expected_answer": "e", "answer": "X [1]. For Y, I don’t know.", "source_ids": ["p"],
         "judge": "WRONG", "refused": False, "cites": True},  # half answer, was never judged
        {"question": "q3", "expected_answer": "", "answer": "I don’t know", "source_ids": [],
         "refused": False, "cites": False},  # unanswerable, curly refusal was missed
    ]
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "run_summary.json").write_text(json.dumps({"retrieval": {"hit@1": 0.5}, "config": {}}), encoding="utf-8")
    monkeypatch.setattr(rejudge, "grade", lambda r: {"q1": "WRONG", "q2": "PARTIAL"}[r["question"]])

    assert rejudge.outdated_runs(tmp_path) == ["run"]
    assert rejudge.rejudge("run", tmp_path) == 2
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["answers (answerable, LLM-judged)"]["partial"] == 0.5
    assert summary["dont_know_said"] == 1.0
    assert summary["retrieval"] == {"hit@1": 0.5}  # untouched
    assert rejudge.outdated_runs(tmp_path) == []  # graded under the current rules now


def test_a_partial_answer_is_not_only_a_refusal():
    """Half an answer ("Block B uses X [1]. For Block A I don't know.") must reach the judge, which can say PARTIAL."""
    assert not run_eval.only_refusal("Block B uses the course reader [1]. For Block A, I don't know [3].")


def _item():
    return {"id": "q1", "question": "when is it due", "expected_answer": "Friday", "source_ids": ["p1"], "split": "dev"}


def _fake_pipeline(monkeypatch, answer="It is due Friday [1]."):
    chunks = [{"doc_id": "p1", "text": "due Friday"}]
    out = {"answer": answer, "search_query": "q", "timing_s": {"rewrite": 0, "retrieve": 0, "generate": 0},
           "chunks": chunks, "context": chunks}
    monkeypatch.setattr(run_eval, "rag_answer", lambda *a, **kw: out)


def test_claude_judge_mode_never_calls_the_local_judge(monkeypatch):
    _fake_pipeline(monkeypatch)
    monkeypatch.setattr(run_eval.ollama, "chat", lambda **kw: (_ for _ in ()).throw(AssertionError("local judge used")))
    result = run_eval.evaluate_one(_item(), judge="claude")
    assert "judge" not in result and result["hit_rank"] == 1


def test_local_judge_mode_still_grades(monkeypatch):
    _fake_pipeline(monkeypatch)
    fake_judge_reply(monkeypatch, "CORRECT")
    assert run_eval.evaluate_one(_item(), judge="local")["judge"] == "CORRECT"


def test_summary_without_local_grades_points_to_the_claude_grades(monkeypatch):
    _fake_pipeline(monkeypatch)
    monkeypatch.setattr(run_eval.ollama, "chat", lambda **kw: (_ for _ in ()).throw(AssertionError("local judge used")))
    results = [run_eval.evaluate_one(_item(), judge="claude")]
    answers = run_eval.answers_summary(results)["answers (answerable, LLM-judged)"]
    assert answers["correct"] is None and "score.py" in answers["graded_by"]
    assert answers["cites_sources"] == 1.0


def test_a_decline_is_not_scored_as_a_missing_i_dont_know():
    """A good decline ("ask the campus desk") is not "I don't know": declines are left to the rubric."""
    import run_eval

    rows = [{"source_ids": [], "expected_behaviour": "decline", "refused": False, "cites": False},
            {"source_ids": [], "expected_behaviour": "dont_know", "refused": True, "cites": False},
            {"source_ids": ["p"], "refused": False, "cites": True}]
    summary = run_eval.answers_summary(rows)
    assert summary["dont_know_said"] == 1.0
    assert summary["declines (graded by the rubric only)"] == 1


def test_score_leaves_na_out_of_correctness_and_counts_good_refusals():
    import score

    results = {"a": {"source_ids": ["p"]}, "c": {"source_ids": ["p"]}, "u": {"source_ids": []}}
    grades = {"a": {"correctness": "correct", "faithfulness": "faithful", "citations": "ok"},
              "c": {"correctness": "n/a", "faithfulness": "faithful", "citations": "ok", "behaviour_ok": True},
              "u": {"correctness": "n/a", "faithfulness": "faithful", "citations": "n/a", "behaviour_ok": True}}
    stats = score.judge_stats(grades, results)
    assert stats["correct"] == 1.0 and stats["graded for correctness"] == 1  # the clarify question is not in it
    assert stats["unanswerable handled right"] == 1.0
