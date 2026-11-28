"""Steps 2-4 of building more eval questions, around the Claude writers and labellers (question_writer.md,
question_labeller.md). Everything stays in evals/drafts/question_build/ (git-ignored: course material).

  writer    groups.json -> writer<N>/pack.jsonl: per sampled section its place on the site, an asker (year, block,
            a date inside that block) and a style and kind, assigned in rotation so every group gets a mix.
  labeller  writer<N>/questions.jsonl -> labeller<N>/pack.jsonl: each question with its full page (target section
            marked) and the calendar facts for the asker's date. The labeller is a different agent from the writer.
  assemble  labeller<N>/labels.jsonl -> evals/golden_generated.jsonl, after checks in code: every evidence phrase
            must occur exactly in its page, labels must be valid, unrealistic questions are dropped.
  second    a random sample, mixed over all packs, for an independent second labeller (second/pack.jsonl).
  agreement how often the two labellers agree (behaviour; where the answer is), and which items to review.

Run:  uv run python evals/question_packs.py writer --packs 4
      uv run python evals/question_packs.py labeller --packs 4
      uv run python evals/question_packs.py assemble
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from ragapp.calendar_facts import calendar_facts
from ragapp.ingest import load_corpus
from ragapp.resolver import load_calendar
from ragapp.student import StudentContext, describe

EVALS_DIR = Path(__file__).resolve().parent
BUILD = EVALS_DIR / "drafts" / "question_build"
OUT = EVALS_DIR / "golden_generated.jsonl"
STYLES = ("specific", "vague", "time", "informal")
KINDS = ["answer"] * 17 + ["dont_know"] * 2 + ["decline"]  # 85% / 10% / 5%, in rotation
BEHAVIOURS = {"answer", "dont_know", "decline", "clarify"}
TYPES = {"schedule", "deadline", "overview", "rules", "howto", "concept", "people", "out_of_scope"}
DEFAULT_TODAY = date(2026, 11, 24)  # the student set's date: Block B (Year 3: semester 1), teaching week 3


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def asker(segment: str, rng: random.Random) -> dict:
    """Who asks about a section: a student of that segment, on the Tuesday of week 3 of its block."""
    year_cal = load_calendar()[0]
    parts = segment.split()
    if segment == "shared" or len(parts) == 1:
        year = parts[0] if parts[0] != "shared" else rng.choice(["Year1", "Year2", "Year3"])
        return {"year": year, "block": "Semester1" if year == "Year3" else "BlockB", "today": DEFAULT_TODAY.isoformat()}
    year, block = parts[0], parts[1]  # merged pages ("Year1 BlockA BlockB"): the first block
    letter = {"Semester1": "A", "Semester2": "C"}.get(block, block[-1])
    week3 = next(w for w in year_cal.blocks[letter].weeks if w.number == 3)
    return {"year": year, "block": block, "today": (week3.monday + timedelta(days=1)).isoformat()}


def writer(packs: int) -> None:
    sample = json.loads((BUILD / "groups.json").read_text(encoding="utf-8"))["sample"]
    rng = random.Random(7)
    items = []
    for n, s in enumerate(sample):
        items.append({"item": f"g{n:03d}", "segment": s["segment"], "title": s["title"], "headings": s["headings"],
                      "section_headings": s["section_headings"], "asker": asker(s["segment"], rng),
                      "style": STYLES[n % len(STYLES)], "kind": KINDS[n % len(KINDS)]})
    rng.shuffle(items)
    for p in range(packs):
        write_jsonl(BUILD / f"writer{p + 1}" / "pack.jsonl", items[p::packs])
    print(f"{len(items)} items in {packs} writer packs; kinds:",
          {k: sum(i["kind"] == k for i in items) for k in set(KINDS)})


def marked_page(text: str, chunk_index: int, step: int, size: int) -> str:
    start = chunk_index * step
    end = min(start + size, len(text))
    return f"{text[:start]}<<<SECTION\n{text[start:end]}\nSECTION>>>{text[end:]}"


def labeller(packs: int) -> None:
    from ragapp import config

    sample = {f"g{n:03d}": s for n, s in enumerate(json.loads((BUILD / "groups.json").read_text(encoding="utf-8"))["sample"])}
    written = {q["item"]: q for p in sorted(BUILD.glob("writer*/questions.jsonl")) for q in read_jsonl(p)}
    plan = {i["item"]: i for p in sorted(BUILD.glob("writer*/pack.jsonl")) for i in read_jsonl(p)}
    docs = {d.id: d for d in load_corpus()}
    items = []
    for item_id, q in sorted(written.items()):
        s, a = sample[item_id], plan[item_id]["asker"]
        ctx = StudentContext(date.fromisoformat(a["today"]), a["year"], a["block"])
        items.append({"item": item_id, "question": q["question"], "asker": a, "kind": plan[item_id]["kind"],
                      "doc_id": s["doc_id"], "title": s["title"],
                      "calendar": [describe(ctx), *calendar_facts(q["question"], ctx)],
                      "page_text": marked_page(docs[s["doc_id"]].text, s["chunk_index"],
                                               config.CHUNK_SIZE - config.CHUNK_OVERLAP, config.CHUNK_SIZE)})
    for p in range(packs):
        write_jsonl(BUILD / f"labeller{p + 1}" / "pack.jsonl", items[p::packs])
    print(f"{len(items)} questions in {packs} labeller packs (missing from writers: {len(plan) - len(written)})")


def assemble() -> None:
    sample = {f"g{n:03d}": s for n, s in enumerate(json.loads((BUILD / "groups.json").read_text(encoding="utf-8"))["sample"])}
    plan = {i["item"]: i for p in sorted(BUILD.glob("writer*/pack.jsonl")) for i in read_jsonl(p)}
    written = {q["item"]: q for p in sorted(BUILD.glob("writer*/questions.jsonl")) for q in read_jsonl(p)}
    labels = {x["item"]: x for p in sorted(BUILD.glob("labeller*/labels.jsonl")) for x in read_jsonl(p)}
    second_path = BUILD / "second" / "labels.jsonl"
    second_labels = {x["item"]: x for x in read_jsonl(second_path)} if second_path.exists() else {}
    docs = {d.id: d.text for d in load_corpus()}
    rows, dropped = [], {"unrealistic": 0, "invalid label": 0, "evidence not in page": 0, "no label": 0,
                         "labellers disagree": 0}
    for item_id, q in sorted(written.items()):
        lab, s = labels.get(item_id), sample[item_id]
        if lab is None:
            dropped["no label"] += 1
            continue
        if item_id in second_labels and second_labels[item_id]["expected_behaviour"] != lab.get("expected_behaviour"):
            dropped["labellers disagree"] += 1  # a doubtful label never decides a result
            continue
        if not lab.get("realistic", True):
            dropped["unrealistic"] += 1
            continue
        behaviour = lab.get("expected_behaviour")
        if behaviour not in BEHAVIOURS or lab.get("question_type") not in TYPES:
            dropped["invalid label"] += 1
            continue
        phrases = (lab.get("evidence") or []) if behaviour == "answer" else []
        if behaviour == "answer" and (not phrases or any(p not in docs[s["doc_id"]] for p in phrases)):
            dropped["evidence not in page"] += 1
            continue
        rows.append({
            "id": item_id, "question": q["question"], "expected_answer": lab["expected_answer"],
            "source_ids": [s["doc_id"]] if behaviour == "answer" else [],
            "type": "generated", "style": plan[item_id]["style"], "user_context": plan[item_id]["asker"],
            "evidence": [{"doc_id": s["doc_id"], "phrase": p} for p in phrases],
            "split": s["split"], "question_type": lab["question_type"], "expected_behaviour": behaviour,
            "group": {"segment": s["segment"], "topic": s["topic"]}, "kind_asked": plan[item_id]["kind"],
        })
    write_jsonl(OUT, rows)
    print(f"{len(rows)} questions -> {OUT.name} ({sum(r['split'] == 'dev' for r in rows)} dev, "
          f"{sum(r['split'] == 'test' for r in rows)} test); dropped: {dropped}")
    print("expected behaviour:", {b: sum(r["expected_behaviour"] == b for r in rows) for b in sorted(BEHAVIOURS)})


def second(n: int) -> None:
    """A random sample of labeller items, mixed over all packs, for an independent second labeller (second/pack.jsonl)."""
    items = [i for p in sorted(BUILD.glob("labeller*/pack.jsonl")) for i in read_jsonl(p)]
    rng = random.Random(11)
    write_jsonl(BUILD / "second" / "pack.jsonl", rng.sample(items, n))
    print(f"{n} of {len(items)} items for the second labeller")


def section_spans(page: str, phrases: list[str], reach: int = 300) -> list[tuple[int, int]]:
    return [(i - reach, i + len(p) + reach) for p in phrases if (i := page.find(p)) >= 0]


def agreement() -> None:
    """How often two independent labellers agree: on the expected behaviour, and for questions both call answerable,
    on WHERE the answer is (evidence phrases within 300 characters of each other in the page)."""
    first = {x["item"]: x for p in sorted(BUILD.glob("labeller*/labels.jsonl")) for x in read_jsonl(p)}
    pack = {i["item"]: i for i in read_jsonl(BUILD / "second" / "pack.jsonl")}
    second_labels = {x["item"]: x for x in read_jsonl(BUILD / "second" / "labels.jsonl")}
    pages = {d.id: d.text for d in load_corpus()}
    same_behaviour, both_answer, same_place, disagree = 0, 0, 0, []
    for item_id, b in second_labels.items():
        a = first[item_id]
        if a["expected_behaviour"] == b["expected_behaviour"]:
            same_behaviour += 1
        else:
            disagree.append(item_id)
        if a["expected_behaviour"] == b["expected_behaviour"] == "answer":
            both_answer += 1
            page = pages[pack[item_id]["doc_id"]]
            spans_a, spans_b = section_spans(page, a["evidence"]), section_spans(page, b["evidence"])
            if any(s < e2 and s2 < e for s, e in spans_a for s2, e2 in spans_b):
                same_place += 1
            else:
                disagree.append(item_id)
    n = len(second_labels)
    print(f"second labeller: {n} items; same expected behaviour {same_behaviour}/{n}; "
          f"answer in the same place {same_place}/{both_answer} of those both call answerable")
    print("to review (disagreements):", ", ".join(sorted(set(disagree))) or "none")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["writer", "labeller", "assemble", "second", "agreement"])
    parser.add_argument("--packs", type=int, default=4)
    parser.add_argument("--sample", type=int, default=40, help="second step: items for the second labeller")
    args = parser.parse_args()
    {"writer": lambda: writer(args.packs), "labeller": lambda: labeller(args.packs), "assemble": assemble,
     "second": lambda: second(args.sample), "agreement": agreement}[args.step]()


if __name__ == "__main__":
    main()
