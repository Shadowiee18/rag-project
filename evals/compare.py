"""Compare two saved runs question by question: is B really better than A, or is it one question of noise?

Run:  uv run python evals/compare.py dev_before dev_after                 (Claude's grades: did it do the right thing)
      uv run python evals/compare.py dev_before dev_after --metric hit5   (retrieval: right page in the top 5)

Only questions in both runs count (paired). Reports each run's share with a 95% interval, the questions only A or
only B got right, McNemar's exact p-value, and a 95% bootstrap interval of the difference. Rule of thumb from the
research note: with 17 questions B needs about 6 wins and no losses to reach p < 0.05.
Writes evals/results/compare_<a>_vs_<b>.json (numbers only).
"""

import argparse
import json

from score import RESULTS_DIR, ok, read_jsonl
from stats import mcnemar_exact, paired_bootstrap, wilson


def flags(run: str, metric: str) -> dict[str, bool]:
    results = {r["id"]: r for r in read_jsonl(RESULTS_DIR / f"{run}.jsonl")}
    if metric == "hit5":
        return {q: r["hit_rank"] is not None and r["hit_rank"] <= 5 for q, r in results.items() if r["source_ids"]}
    grades = {g["id"]: g for g in read_jsonl(RESULTS_DIR / f"{run}_judge_claude.jsonl")}
    return {q: ok(results[q], g) for q, g in grades.items() if q in results}


def compare(a: dict[str, bool], b: dict[str, bool]) -> dict:
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("no question in both runs")
    fa, fb = [a[q] for q in shared], [b[q] for q in shared]
    only_a = [q for q in shared if a[q] and not b[q]]
    only_b = [q for q in shared if b[q] and not a[q]]
    return {
        "questions": len(shared),
        "a": {"right": sum(fa), "95%": wilson(sum(fa), len(shared))},
        "b": {"right": sum(fb), "95%": wilson(sum(fb), len(shared))},
        "only_a_right": len(only_a),
        "only_b_right": len(only_b),
        "mcnemar_p": mcnemar_exact(len(only_a), len(only_b)),
        "difference_b_minus_a_95%": paired_bootstrap(fa, fb),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--metric", choices=["ok", "hit5"], default="ok")
    args = parser.parse_args()
    result = {"run_a": args.a, "run_b": args.b, "metric": args.metric, **compare(flags(args.a, args.metric), flags(args.b, args.metric))}
    (RESULTS_DIR / f"compare_{args.a}_vs_{args.b}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
