"""Real student questions -> labelled eval questions, with two blind labellers instead of a person checking each.

  import CSV..   the form's CSV export (evals/form.md) -> evals/collected/questions.jsonl: consented rows only,
                 one question per line of the answer, emails / phone and student numbers removed, duplicates dropped
  batches        -> evals/collected/label/instructions.md + batch_NN.md for the labellers (Claude subagents, each
                 sees only the instructions and a batch; two or three labellers label every batch, blind)
  agree          the labellers' out_NN_<name>.jsonl -> category and behaviour by majority (2 of 2, or 2 of 3):
                   evals/golden_collected_behaviour.jsonl  clarify / dont_know / decline questions, ready for run_eval
                   evals/collected/to_answer.jsonl         answer questions: still need an expected answer + pages
                   evals/collected/review.jsonl            no majority (a third labeller, not a person, settles it)
                 and evals/results/collected_labels_summary.json (numbers only: agreement, kappa, counts)
  coverage       questions per category, behaviour and asker segment against the targets (question_matrix.py)

Everything under evals/collected/ and evals/golden*.jsonl is git-ignored: students' text about course material.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from question_matrix import (BEHAVIOURS, CATEGORIES, SEGMENTS, TARGET_PER_BEHAVIOUR, TARGET_PER_CATEGORY,
                             TARGET_TOTAL)
from score import cohens_kappa

EVALS_DIR = Path(__file__).resolve().parent
COLLECTED = EVALS_DIR / "collected"
SUMMARY = EVALS_DIR / "results" / "collected_labels_summary.json"
BATCH = 50
TEST_SHARE = 0.5  # half of every collected question set is held out

# The form's question titles (evals/form.md); the export has one column per title.
CONSENT, SEGMENT, QUESTIONS, TEMPTED, WHEN = "Consent", "Year and block", "Your questions", "Tempted questions", "Completion time"
TIME_FORMATS = ("%m/%d/%y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%d-%m-%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S")
# emails; student numbers (6-7 digits on their own); phone numbers (9+ digits, spaces or dashes between). A date
# like 2026-11-27 (8 digits) stays.
PERSONAL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b\d{6,7}\b|\+?\d(?:[ \-]?\d){8,}")


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------- import


def parse_segment(text: str) -> tuple[str, str]:
    """'Year 2 - Block B' -> ('Year2', 'BlockB'); 'Year 3 - Semester 1' -> ('Year3', 'Semester1')."""
    found = re.search(r"Year\s*(\d)\D+(Block|Semester)\s*([A-D1-2])", text, re.IGNORECASE)
    if not found:
        raise ValueError(f"not a year and block: {text!r}")
    return f"Year{found[1]}", f"{found[2].capitalize()}{found[3].upper()}"


def parse_day(text: str) -> str:
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(text.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"unknown date format in {WHEN!r}: {text!r}")


def split_questions(text: str) -> list[str]:
    """One question per line; list marks removed; personal numbers and emails replaced."""
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if len(line) >= 2:
            out.append(PERSONAL.sub("[removed]", line))
    return out


def import_rows(rows: list[dict], known: list[dict]) -> tuple[list[dict], dict]:
    """Form rows -> new questions (not in known). Returns (questions, counts)."""
    seen = {(q["question"].lower(), q["user_context"]["year"], q["user_context"]["block"]) for q in known}
    counts, out = Counter(), []
    for row in rows:
        if not row.get(CONSENT, "").strip().lower().startswith("yes"):
            counts["no_consent"] += 1
            continue
        year, block = parse_segment(row[SEGMENT])
        today = parse_day(row[WHEN])
        for kind, column in (("question", QUESTIONS), ("tempted", TEMPTED)):
            for question in split_questions(row.get(column, "")):
                key = (question.lower(), year, block)
                if key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                counts["removed_personal_numbers"] += "[removed]" in question
                out.append({"id": "c" + stable_hash("|".join(key))[:8], "question": question, "asked_as": kind,
                            "user_context": {"today": today, "year": year, "block": block}, "style": "student",
                            "source": "form"})
    counts["imported"] = len(out)
    return out, dict(counts)


# ---------------------------------------------------------------- labelling


def instructions() -> str:
    lines = [f"- `{slug}`: {definition}" for slug, (_, _, definition) in CATEGORIES.items()]
    return (EVALS_DIR / "collect_labeller.md").read_text(encoding="utf-8").replace("{categories}", "\n".join(lines))


def asker(q: dict) -> str:
    ctx = q["user_context"]
    return f"Year {ctx['year'][-1]} {ctx['block'][:-1]} {ctx['block'][-1]}, {ctx['today']}"


def batch_files(questions: list[dict], size: int = BATCH) -> list[str]:
    """Batch texts: question lines only (no labels from anyone, so every labeller is blind)."""
    return ["# Questions\n\n" + "".join(f"- {q['id']} | {asker(q)} | {q['question']}\n" for q in questions[i:i + size])
            for i in range(0, len(questions), size)]


def majority(values: list[str]) -> str | None:
    value, n = Counter(values).most_common(1)[0]
    return value if n >= 2 else None


def agree(questions: list[dict], labels: dict[str, dict[str, dict]]) -> tuple[list[dict], list[dict], dict]:
    """labels: {labeller: {question id: label row}}. Returns (agreed, review, summary numbers)."""
    names = sorted(labels)
    assert len(names) in (2, 3), "two labellers, or three when a third settles disagreements"
    agreed, review, dropped = [], [], 0
    for q in questions:
        rows = [labels[n].get(q["id"]) for n in names]
        if any(r is None for r in rows):
            raise ValueError(f"{q['id']}: not labelled by every labeller")
        if any(r.get("personal_data") for r in rows):
            dropped += 1
            continue
        category = majority([r["category"] for r in rows])
        behaviour = majority([r["behaviour"] for r in rows])
        if category in CATEGORIES and behaviour in BEHAVIOURS:
            split = "test" if int(stable_hash(q["id"])[:8], 16) / 0xFFFFFFFF < TEST_SHARE else "dev"
            agreed.append({**q, "category": category, "expected_behaviour": behaviour, "split": split})
        else:
            review.append({**q, "labels": {n: r for n, r in zip(names, rows)}})
    a, b = names[0], names[1]
    shared = [q["id"] for q in questions if not any(labels[n][q["id"]].get("personal_data") for n in names)]
    summary = {
        "questions": len(questions), "dropped_personal_data": dropped, "agreed": len(agreed), "to_review": len(review),
        f"kappa_category_{a}_{b}": cohens_kappa([labels[a][i]["category"] for i in shared], [labels[b][i]["category"] for i in shared]) if shared else None,
        f"kappa_behaviour_{a}_{b}": cohens_kappa([labels[a][i]["behaviour"] for i in shared], [labels[b][i]["behaviour"] for i in shared]) if shared else None,
        "by_behaviour": dict(Counter(q["expected_behaviour"] for q in agreed)),
    }
    return agreed, review, summary


def golden_rows(agreed: list[dict]) -> tuple[list[dict], list[dict]]:
    """(behaviour questions ready for run_eval, answer questions that still need an expected answer and pages)."""
    ready = [{**q, "expected_answer": f"(behaviour: {q['expected_behaviour']})", "source_ids": []}
             for q in agreed if q["expected_behaviour"] != "answer"]
    return ready, [q for q in agreed if q["expected_behaviour"] == "answer"]


# ---------------------------------------------------------------- coverage


def coverage(agreed: list[dict]) -> dict:
    by_category = Counter(q["category"] for q in agreed)
    by_behaviour = Counter(q["expected_behaviour"] for q in agreed)
    by_segment = Counter(f"{q['user_context']['year']} {q['user_context']['block']}" for q in agreed)
    return {
        "total": f"{len(agreed)}/{TARGET_TOTAL}",
        "category_short": {c: f"{by_category[c]}/{TARGET_PER_CATEGORY}" for c in CATEGORIES if by_category[c] < TARGET_PER_CATEGORY},
        "behaviour_short": {b: f"{by_behaviour[b]}/{TARGET_PER_BEHAVIOUR}" for b in BEHAVIOURS if by_behaviour[b] < TARGET_PER_BEHAVIOUR},
        "by_asker_segment": {s: by_segment[s] for s in SEGMENTS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("import").add_argument("csv", nargs="+", type=Path)
    sub.add_parser("batches")
    sub.add_parser("agree").add_argument("--labellers", default="a,b", help="names in out_NN_<name>.jsonl, e.g. a,b or a,b,c")
    sub.add_parser("coverage")
    args = parser.parse_args()
    questions_path = COLLECTED / "questions.jsonl"
    if args.step == "import":
        known = read_jsonl(questions_path)
        rows = [row for path in args.csv for row in csv.DictReader(path.open(encoding="utf-8-sig", newline=""))]
        new, counts = import_rows(rows, known)
        write_jsonl(questions_path, known + new)
        print(json.dumps(counts))
    elif args.step == "batches":
        out = COLLECTED / "label"
        out.mkdir(parents=True, exist_ok=True)
        (out / "instructions.md").write_text(instructions(), encoding="utf-8")
        texts = batch_files(read_jsonl(questions_path))
        for n, text in enumerate(texts):
            (out / f"batch_{n:02d}.md").write_text(text, encoding="utf-8")
        print(f"{len(texts)} batches in {out}: each labeller writes out_NN_<name>.jsonl")
    elif args.step == "agree":
        names = args.labellers.split(",")
        labels = {n: {r["id"]: r for p in sorted((COLLECTED / "label").glob(f"out_*_{n}.jsonl")) for r in read_jsonl(p)}
                  for n in names}
        agreed, review, summary = agree(read_jsonl(questions_path), labels)
        ready, to_answer = golden_rows(agreed)
        write_jsonl(EVALS_DIR / "golden_collected_behaviour.jsonl", ready)
        write_jsonl(COLLECTED / "to_answer.jsonl", to_answer)
        write_jsonl(COLLECTED / "review.jsonl", review)
        write_jsonl(COLLECTED / "labelled.jsonl", agreed)
        summary["coverage"] = coverage(agreed)
        SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    elif args.step == "coverage":
        print(json.dumps(coverage(read_jsonl(COLLECTED / "labelled.jsonl")), indent=2))


if __name__ == "__main__":
    main()
