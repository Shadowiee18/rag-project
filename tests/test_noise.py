"""evals/noise.py: totals, spread and flips over repeated runs (no models)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import noise  # noqa: E402


def test_spread_and_flips(tmp_path, monkeypatch):
    monkeypatch.setattr(noise, "RESULTS_DIR", tmp_path)
    runs = {"a": [(1, True, "x"), (9, False, "y")], "b": [(1, True, "x"), (2, False, "z")]}
    for name, rows in runs.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(
            json.dumps({"id": f"q{n}", "source_ids": ["p"], "hit_rank": rank, "refused": refused, "answer": text}) + "\n"
            for n, (rank, refused, text) in enumerate(rows)), encoding="utf-8")
    out = noise.noise(["a", "b"])
    top5 = out["measures"]["right page in top 5"]
    assert top5["per_run"] == [1, 2] and top5["spread"] == 1 and top5["questions_that_flip"] == 1
    assert out["measures"]["says I don't know"]["spread"] == 0
    assert out["answer text identical in every run"] == 1
