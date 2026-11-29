"""How much do eval numbers move when nothing changes? The same setup run several times on the same questions.

For each automatic measure: the total per run, the spread (largest minus smallest total), and how many questions
flip between runs. An experiment's difference is only worth reading if it is clearly bigger than this spread.

Run:  uv run python evals/noise.py noise1_student noise2_student noise3_student
"""

import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

MEASURES = {
    "right page in top 5": lambda r: bool(r.get("hit_rank")) and r["hit_rank"] <= 5,
    "all answer text in context": lambda r: r.get("evidence_found@5") == 1,
    "says I don't know": lambda r: bool(r.get("refused")),
}


def load(run: str) -> dict[str, dict]:
    lines = (RESULTS_DIR / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, filter(None, lines))}


def noise(runs: list[str]) -> dict:
    loaded = [load(run) for run in runs]
    ids = sorted(set.intersection(*(set(x) for x in loaded)))
    out = {"runs": runs, "questions": len(ids), "measures": {}}
    for name, flag in MEASURES.items():
        scope = [i for i in ids if name == "says I don't know" or loaded[0][i].get("source_ids")]
        totals = [sum(flag(run[i]) for i in scope) for run in loaded]
        flips = sum(len({flag(run[i]) for run in loaded}) > 1 for i in scope)
        out["measures"][name] = {"of": len(scope), "per_run": totals, "spread": max(totals) - min(totals),
                                 "questions_that_flip": flips}
    out["answer text identical in every run"] = sum(len({run[i]["answer"] for run in loaded}) == 1 for i in ids)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    print(json.dumps(noise(args.runs), indent=2))


if __name__ == "__main__":
    main()
