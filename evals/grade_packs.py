"""Two independent graders on the same answers, to see how far a "right answers" count can be trusted.

  pack      runs -> <folder>/grader1/ and grader2/: pack.jsonl (question, labels, what the system saw, the answer, in a
            shuffled order) + judge_rubric.md. Each grader is a separate agent that sees only its own folder.
  collect   <folder>/grader<N>/grades.jsonl -> evals/results/<run>_judge_claude.jsonl (grader 1) and
            <run>_judge_claude2.jsonl (grader 2); score.py then reports each grader and their agreement.
  agreement where the two graders differ (correctness, behaviour_ok): the only answers a person needs to read.

Run:  uv run python evals/grade_packs.py pack noise1_student noise1_page --folder <scratch folder>
      uv run python evals/grade_packs.py collect noise1_student noise1_page --folder <scratch folder>
  (collect with the runs in the same order as pack: a grader's ids are the question's id + "#" + the run's place)
      uv run python evals/grade_packs.py agreement noise1_student noise1_page
"""

import argparse
import json
import random
import shutil
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALS_DIR / "results"
GRADERS = ("grader1", "grader2")
SHOWN = ("question", "expected_behaviour", "expected_answer", "readings", "student", "calendar", "context", "answer")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def key(question_id: str, run_number: int) -> str:
    """The id a grader sees: the question's, plus the run's place in the list, so two runs of the same questions
    (before / after a change) can be graded in one pack without the grader knowing which run an answer is from."""
    return f"{question_id}#{run_number}"


def pack(runs: list[str], folder: Path) -> None:
    items = []
    for n, run in enumerate(runs, start=1):
        for r in read_jsonl(RESULTS_DIR / f"{run}.jsonl"):
            behaviour = r.get("expected_behaviour") or ("answer" if r["source_ids"] else "dont_know")
            items.append({"id": key(r["id"], n), **{k: r.get(k) for k in SHOWN}, "expected_behaviour": behaviour})
    random.Random(5).shuffle(items)  # no grader sees the questions grouped by set
    for name in GRADERS:
        write_jsonl(folder / name / "pack.jsonl", items)
        shutil.copy(EVALS_DIR / "judge_rubric.md", folder / name / "judge_rubric.md")
    print(f"{len(items)} answers in {', '.join(GRADERS)} ({folder})")


def collect(runs: list[str], folder: Path) -> None:
    for name, suffix in zip(GRADERS, ("claude", "claude2")):
        grades = {g["id"]: g for g in read_jsonl(folder / name / "grades.jsonl")}
        for n, run in enumerate(runs, start=1):
            ids = [r["id"] for r in read_jsonl(RESULTS_DIR / f"{run}.jsonl")]
            missing = [i for i in ids if key(i, n) not in grades]
            write_jsonl(RESULTS_DIR / f"{run}_judge_{suffix}.jsonl",
                        [{**grades[key(i, n)], "id": i} for i in ids if key(i, n) in grades])
            print(f"{name} -> {run}_judge_{suffix}.jsonl ({len(ids) - len(missing)} grades, missing {missing or 'none'})")


def agreement(runs: list[str]) -> None:
    same_correct = same_ok = n_correct = n = 0
    differ = []
    for run in runs:
        a = {g["id"]: g for g in read_jsonl(RESULTS_DIR / f"{run}_judge_claude.jsonl")}
        b = {g["id"]: g for g in read_jsonl(RESULTS_DIR / f"{run}_judge_claude2.jsonl")}
        for i in sorted(set(a) & set(b)):
            n += 1
            same_ok += a[i]["behaviour_ok"] == b[i]["behaviour_ok"]
            if a[i]["correctness"] != "n/a" or b[i]["correctness"] != "n/a":
                n_correct += 1
                same_correct += a[i]["correctness"] == b[i]["correctness"]
            if a[i]["correctness"] != b[i]["correctness"] or a[i]["behaviour_ok"] != b[i]["behaviour_ok"]:
                differ.append(f"{run} {i}: correctness {a[i]['correctness']} vs {b[i]['correctness']}, "
                              f"behaviour_ok {a[i]['behaviour_ok']} vs {b[i]['behaviour_ok']}")
    print(f"{n} answers: same correctness {same_correct}/{n_correct}, same behaviour_ok {same_ok}/{n}")
    print("differ:", *differ, sep="\n  ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["pack", "collect", "agreement"])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--folder", type=Path, help="pack / collect: where the graders' folders are (outside the repo)")
    args = parser.parse_args()
    if args.step == "agreement":
        agreement(args.runs)
    else:
        {"pack": pack, "collect": collect}[args.step](args.runs, args.folder)


if __name__ == "__main__":
    main()
