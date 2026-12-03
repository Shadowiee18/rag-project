"""Score a finished eval run with extra judges, without re-running the RAG system.

Run:  uv run python evals/score.py phase2_start

Reads   evals/results/<run>.jsonl                 (answers + the chunks each answer saw)
        evals/golden_set.jsonl                    (evidence phrases, if present)
        evals/results/<run>_judge_claude.jsonl    (optional: grades by Claude, following judge_rubric.md)
        evals/results/<run>_judge_claude2.jsonl   (optional: a second, independent Claude grader)
        evals/results/<run>_judge_human.jsonl     (optional: grades by a person, same format)
Writes  evals/results/<run>_score.json

With rubric v1.3 grades (a "behaviour" per question) it also scores behaviour: per expected behaviour, over- and
under-refusal, per category, and a CRAG-style score (Yang et al. 2024: right +1, half +0.5, abstain 0, wrong -1),
so a wrong answer costs more than an honest "I don't know".
"""

import json
import sys
from collections import Counter
from pathlib import Path

from stats import wilson

EVALS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALS_DIR / "results"
LOCAL_TO_RUBRIC = {"CORRECT": "correct", "PARTIAL": "partial", "WRONG": "wrong"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two graders, corrected for the agreement you'd get by chance.

    1 = perfect, 0 = no better than chance. Rules of thumb: >0.6 acceptable, >0.8 strong.
    """
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in set(a) | set(b)) / (n * n)
    return round((observed - expected) / (1 - expected), 3) if expected < 1 else 1.0


def judge_stats(grades: dict[str, dict], results: dict[str, dict]) -> dict:
    # Correctness is "n/a" for questions whose expected behaviour is not "answer" (rubric v1.3+): not in its denominator.
    answerable = [g for qid, g in grades.items() if results[qid]["source_ids"] and g["correctness"] != "n/a"]
    unanswerable = [g for qid, g in grades.items() if not results[qid]["source_ids"]]

    def share(items, key, value):
        return round(sum(g[key] == value for g in items) / len(items), 3) if items else None

    refused_ok = [g.get("behaviour_ok", g["correctness"] == "correct") for g in unanswerable]  # older grades: correctness
    return {
        "graded": len(grades),
        "correct": share(answerable, "correctness", "correct"),
        "partial": share(answerable, "correctness", "partial"),
        "wrong": share(answerable, "correctness", "wrong"),
        "faithful (all)": share(list(grades.values()), "faithfulness", "faithful"),
        "citations ok (answered)": share([g for g in grades.values() if g["citations"] != "n/a"], "citations", "ok"),
        "graded for correctness": len(answerable),
        "unanswerable handled right": round(sum(refused_ok) / len(refused_ok), 3) if refused_ok else None,
    }


def expected_behaviour(result: dict) -> str:
    return result.get("expected_behaviour") or ("answer" if result["source_ids"] else "dont_know")


def ok(result: dict, grade: dict) -> bool:
    """Did the system do the right thing? Answer questions: a correct answer. Others: the right behaviour."""
    if expected_behaviour(result) == "answer":
        return grade["correctness"] == "correct"
    if "behaviour_ok" not in grade:  # rubric v1.2 and older: an unanswerable question is "correct" when refused
        return grade["correctness"] == "correct"
    return bool(grade["behaviour_ok"])


def crag(result: dict, grade: dict) -> float:
    """+1 right, +0.5 partial, 0 abstained (or asked back), -1 wrong or answered what it should not."""
    if expected_behaviour(result) == "answer":
        if grade["behaviour"] != "answered":
            return 0.0
        return {"correct": 1.0, "partial": 0.5}.get(grade["correctness"], -1.0)
    if grade.get("behaviour_ok"):
        return 1.0
    return -1.0 if grade["behaviour"] == "answered" else 0.0


def behaviour_stats(grades: dict[str, dict], results: dict[str, dict]) -> dict:
    rows = [(results[q], g) for q, g in grades.items() if "behaviour" in g]
    if not rows:
        return {}

    def share(pairs: list) -> dict:
        k = sum(ok(r, g) for r, g in pairs)
        return {"n": len(pairs), "ok": k, "ok_95%": wilson(k, len(pairs))}

    by_expected = {b: share([(r, g) for r, g in rows if expected_behaviour(r) == b])
                   for b in sorted({expected_behaviour(r) for r, _ in rows})}
    by_category = {c: share([(r, g) for r, g in rows if r.get("category") == c])
                   for c in sorted({r["category"] for r, _ in rows if r.get("category")})}
    should_answer = [g for r, g in rows if expected_behaviour(r) == "answer"]
    should_decline = [g for r, g in rows if expected_behaviour(r) == "decline"]
    return {
        "crag_score": round(sum(crag(r, g) for r, g in rows) / len(rows), 3),
        "all": share(rows),
        "by_expected_behaviour": by_expected,
        "by_category": by_category,
        # over-refusal: a fair question declined or "don't know"; under-refusal: did what it should have declined
        "over_refusal": f"{sum(g['behaviour'] in ('declined', 'dont_know') for g in should_answer)}/{len(should_answer)}",
        "under_refusal": f"{sum(g['behaviour'] == 'answered' for g in should_decline)}/{len(should_decline)}",
    }


def agreement(name_a: str, a: dict[str, str], name_b: str, b: dict[str, str]) -> dict:
    shared = sorted(set(a) & set(b))
    labels_a, labels_b = [a[q] for q in shared], [b[q] for q in shared]
    return {
        "pair": f"{name_a} vs {name_b}",
        "questions": len(shared),
        "same_label": round(sum(x == y for x, y in zip(labels_a, labels_b)) / len(shared), 3),
        "cohens_kappa": cohens_kappa(labels_a, labels_b),
        "disagreements": [f"{q}: {a[q]} vs {b[q]}" for q in shared if a[q] != b[q]],
    }


def main() -> None:
    run = sys.argv[1]
    results = {r["id"]: r for r in read_jsonl(RESULTS_DIR / f"{run}.jsonl")}
    golden = {g["id"]: g for g in read_jsonl(EVALS_DIR / "golden_set.jsonl")}
    score: dict = {"run": run}

    # Chunk-level retrieval from the saved context (top 5 = what the LLM saw).
    found = []
    for qid, r in results.items():
        evidence = golden.get(qid, {}).get("evidence")
        if r["source_ids"] and evidence and "context" in r:
            context = "\n".join(c["text"] for c in r["context"])
            found.append(sum(e["phrase"] in context for e in evidence) / len(evidence))
    if found:
        score["evidence_found@5"] = round(sum(found) / len(found), 3)
        score["all_evidence_found@5"] = round(sum(f == 1 for f in found) / len(found), 3)

    # Judges. The local judge only grades correctness of answerable questions.
    labels = {"local": {q: LOCAL_TO_RUBRIC[r["judge"]] for q, r in results.items() if "judge" in r}}
    for judge in ("claude", "claude2", "human"):  # claude2: a second, independent Claude grader (grade_packs.py)
        path = RESULTS_DIR / f"{run}_judge_{judge}.jsonl"
        if path.exists():
            grades = {g["id"]: g for g in read_jsonl(path)}
            score[f"judge_{judge}"] = judge_stats(grades, results)
            if behaviour := behaviour_stats(grades, results):
                score[f"behaviour_{judge}"] = behaviour
            labels[judge] = {q: g["correctness"] for q, g in grades.items() if results[q]["source_ids"]}

    names = [name for name, grades in labels.items() if grades]  # a judge that graded nothing is left out
    score["agreement (correctness, answerable)"] = [
        agreement(names[i], labels[names[i]], names[j], labels[names[j]])
        for i in range(len(names)) for j in range(i + 1, len(names))
    ]

    (RESULTS_DIR / f"{run}_score.json").write_text(json.dumps(score, indent=2), encoding="utf-8")
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main()
