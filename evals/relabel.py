"""Relabel an eval question set with two independent labellers (evals/relabel_labeller.md), and keep only what they
agree on. The labellers see the question, the asker and the calendar facts, and search the whole site; they never
see the old labels. Work files stay in evals/drafts/relabel/ (git-ignored: course material).

  pack       <golden> -> labeller1/ and labeller2/: pack.jsonl (questions) + pages.jsonl (the cleaned site)
  check      every label valid, every evidence phrase found exactly in its page
  agreement  behaviour agreement; for answers, the same place on the site; disagreements -> disagreements.md
  apply      agreed labels (+ decisions.jsonl for the disagreements) -> <golden stem>_v2.jsonl

The app always knows the asker's year and block (it asks once), so a question without a context gets the asker the
set was written for (DEFAULT_ASKER), not "unknown".

Run:  uv run python evals/relabel.py pack --golden evals/golden_student.jsonl
      (two labeller agents, one per folder)
      uv run python evals/relabel.py check
      uv run python evals/relabel.py agreement
      uv run python evals/relabel.py apply --golden evals/golden_student.jsonl
"""

import argparse
import json
from datetime import date
from pathlib import Path

from ragapp.calendar_facts import calendar_facts
from ragapp.ingest import load_corpus
from ragapp.student import StudentContext, describe

EVALS_DIR = Path(__file__).resolve().parent
WORK = EVALS_DIR / "drafts" / "relabel"
LABELLERS = ("labeller1", "labeller2")
BEHAVIOURS = {"answer", "clarify", "dont_know", "decline"}
DEFAULT_ASKER = {"today": "2026-11-24", "year": "Year2", "block": "BlockB"}
REACH = 300  # two evidence phrases within this many characters of each other point at the same place


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def asker_of(item: dict) -> dict:
    ctx = item.get("user_context") or {}
    return ctx if ctx.get("year") else DEFAULT_ASKER


def pack(golden: Path) -> None:
    items = []
    for q in read_jsonl(golden):
        a = asker_of(q)
        ctx = StudentContext(date.fromisoformat(a["today"]), a["year"], a.get("block", ""))
        items.append({"item": q["id"], "question": q["question"], "asker": a,
                      "calendar": [describe(ctx), *calendar_facts(q["question"], ctx)]})
    pages = [{"doc_id": d.id, "title": d.metadata.get("title", ""), "year": d.metadata.get("year", ""),
              "block": d.metadata.get("block", ""), "text": d.text} for d in load_corpus()]
    for name in LABELLERS:
        write_jsonl(WORK / name / "pack.jsonl", items)
        write_jsonl(WORK / name / "pages.jsonl", pages)
    print(f"{len(items)} questions and {len(pages)} pages in {', '.join(LABELLERS)} ({WORK})")


def all_evidence(label: dict) -> list[dict]:
    return list(label.get("evidence") or []) + [e for r in label.get("readings") or [] for e in r.get("evidence") or []]


def problems(label: dict, pages: dict[str, str]) -> list[str]:
    """What makes a label invalid (empty list: valid)."""
    out = []
    behaviour = label.get("expected_behaviour")
    if behaviour not in BEHAVIOURS:
        out.append(f"behaviour {behaviour!r}")
    if behaviour == "answer" and not label.get("evidence"):
        out.append("answer without evidence")
    if behaviour == "clarify" and len(label.get("readings") or []) < 2:
        out.append("clarify with fewer than 2 readings")
    for e in all_evidence(label):
        if e.get("phrase", "") not in pages.get(e.get("doc_id"), ""):
            out.append(f"phrase not in {e.get('doc_id')}: {e.get('phrase', '')[:50]!r}")
    return out


def load_labels() -> dict[str, dict[str, dict]]:
    return {name: {x["item"]: x for x in read_jsonl(WORK / name / "labels.jsonl")} for name in LABELLERS}


def check() -> None:
    pages = {d.id: d.text for d in load_corpus()}
    items = [i["item"] for i in read_jsonl(WORK / LABELLERS[0] / "pack.jsonl")]
    for name, labels in load_labels().items():
        missing = [i for i in items if i not in labels]
        bad = {i: p for i, x in labels.items() if (p := problems(x, pages))}
        print(f"{name}: {len(labels)} labels, missing {missing or 'none'}, invalid {len(bad)}")
        for i, p in bad.items():
            print(f"   {i}: {'; '.join(p)}")


def places(label: dict, pages: dict[str, str]) -> list[tuple[str, int, int]]:
    return [(e["doc_id"], i - REACH, i + len(e["phrase"]) + REACH)
            for e in all_evidence(label) if (i := pages.get(e["doc_id"], "").find(e["phrase"])) >= 0]


def same_place(a: dict, b: dict, pages: dict[str, str]) -> bool:
    return any(da == db and s < e2 and s2 < e for da, s, e in places(a, pages) for db, s2, e2 in places(b, pages))


def agreement() -> None:
    """Agree = same behaviour, and for answer / clarify the evidence points at the same place on the site."""
    pages = {d.id: d.text for d in load_corpus()}
    questions = {i["item"]: i for i in read_jsonl(WORK / LABELLERS[0] / "pack.jsonl")}
    first, second = load_labels().values()
    agree, disagree = [], []
    for item in questions:
        a, b = first.get(item), second.get(item)
        if not a or not b or problems(a, pages) or problems(b, pages):
            disagree.append((item, "a label is missing or invalid"))
        elif a["expected_behaviour"] != b["expected_behaviour"]:
            disagree.append((item, f"behaviour: {a['expected_behaviour']} vs {b['expected_behaviour']}"))
        elif a["expected_behaviour"] in ("answer", "clarify") and not same_place(a, b, pages):
            disagree.append((item, "same behaviour, but the answer is in different places"))
        else:
            agree.append(item)
    n = len(questions)
    print(f"agree on {len(agree)}/{n}; disagree on {len(disagree)}")
    lines = ["# Relabel disagreements: decide each one (decisions.jsonl: {\"item\", \"take\": 1 | 2 | \"drop\"})", ""]
    for item, why in disagree:
        q = questions[item]
        lines += [f"## {item}: {q['question']}", f"Asker: {q['asker']}. Why: {why}.", ""]
        for name, labels in (("1", first), ("2", second)):
            x = labels.get(item) or {}
            lines.append(f"- **Labeller {name}**: {x.get('expected_behaviour')}: {x.get('expected_answer', '')}")
            for r in x.get("readings") or []:
                lines.append(f"  - reading: {r.get('reading')}: {r.get('answer')}")
            if x.get("notes"):
                lines.append(f"  - notes: {x['notes']}")
        lines.append("")
    (WORK / "disagreements.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {WORK / 'disagreements.md'}")


def apply(golden: Path) -> None:
    """Agreed items take labeller 1's label (both are valid and agree); disagreements follow decisions.jsonl, and
    are dropped without a decision. The old fields are kept under "old" for comparison."""
    pages = {d.id: d.text for d in load_corpus()}
    first, second = load_labels().values()
    decisions_path = WORK / "decisions.jsonl"
    decisions = {d["item"]: d["take"] for d in read_jsonl(decisions_path)} if decisions_path.exists() else {}
    rows, dropped = [], []
    for q in read_jsonl(golden):
        a, b = first.get(q["id"]), second.get(q["id"])
        agreed = (a and b and not problems(a, pages) and not problems(b, pages)
                  and a["expected_behaviour"] == b["expected_behaviour"]
                  and (a["expected_behaviour"] not in ("answer", "clarify") or same_place(a, b, pages)))
        take = 1 if agreed else decisions.get(q["id"], "drop")
        if take == "drop":
            dropped.append(q["id"])
            continue
        lab = a if take == 1 else b
        evidence = all_evidence(lab)
        rows.append({
            "id": q["id"], "question": q["question"], "split": q["split"], "style": q.get("style", ""),
            "type": q.get("type", ""), "question_type": q.get("question_type", ""),
            "user_context": asker_of(q), "expected_behaviour": lab["expected_behaviour"],
            "expected_answer": lab["expected_answer"], "readings": lab.get("readings") or [],
            "source_ids": list(dict.fromkeys(e["doc_id"] for e in evidence)), "evidence": evidence,
            "conflict": bool(lab.get("conflict")), "date_dependent": bool(lab.get("date_dependent")),
            "notes": lab.get("notes", ""), "label": "two labellers agree" if agreed else f"decided: labeller {take}",
            "old": {k: q.get(k) for k in ("expected_answer", "source_ids", "user_context")},
        })
    out = golden.with_name(f"{golden.stem}_v2.jsonl")
    write_jsonl(out, rows)
    print(f"{len(rows)} questions -> {out.name}; dropped {dropped or 'none'}")
    print("behaviour:", {b: sum(r["expected_behaviour"] == b for r in rows) for b in sorted(BEHAVIOURS)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["pack", "check", "agreement", "apply"])
    parser.add_argument("--golden", type=Path, default=EVALS_DIR / "golden_student.jsonl")
    args = parser.parse_args()
    {"pack": lambda: pack(args.golden), "check": check, "agreement": agreement,
     "apply": lambda: apply(args.golden)}[args.step]()


if __name__ == "__main__":
    main()
