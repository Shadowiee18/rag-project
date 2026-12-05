"""evals/grade_packs.py: two runs of the same questions (before / after a change) graded in one blind pack."""

import json

import grade_packs


def test_two_runs_of_the_same_questions_are_graded_apart_and_collected_under_their_own_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(grade_packs, "RESULTS_DIR", tmp_path)
    for run, answer in (("before", "I don't know"), ("after", "Monday 30 Nov")):
        grade_packs.write_jsonl(tmp_path / f"{run}.jsonl", [{"id": "s04", "source_ids": ["Year2/BlockB"],
                                                             "question": "whats happening next week", "answer": answer}])
    grade_packs.pack(["before", "after"], tmp_path / "packs")
    shown = grade_packs.read_jsonl(tmp_path / "packs" / "grader1" / "pack.jsonl")
    assert sorted(item["id"] for item in shown) == ["s04#1", "s04#2"]  # no run name: the grader is blind to it
    for name in grade_packs.GRADERS:
        grades = [{"id": item["id"], "correctness": "correct" if item["answer"] != "I don't know" else "wrong"}
                  for item in shown]
        grade_packs.write_jsonl(tmp_path / "packs" / name / "grades.jsonl", grades)
    grade_packs.collect(["before", "after"], tmp_path / "packs")
    before = json.loads((tmp_path / "before_judge_claude.jsonl").read_text(encoding="utf-8"))
    after = json.loads((tmp_path / "after_judge_claude.jsonl").read_text(encoding="utf-8"))
    assert (before["id"], before["correctness"]) == ("s04", "wrong")
    assert (after["id"], after["correctness"]) == ("s04", "correct")
