"""Live check of the block search (retrieval only, no answers): does searching a block's own pages help, and is the
intent label worth its LLM call?

Three arms, on today's pipeline (query expansion -> hybrid search -> ColBERT), the same queries for all three:
  off     today: one search over the scope's pages plus the shared pages
  label   the LLM labels a scoped question "block" or "general" (intent.py); "block" adds a search over the scope's
          own pages (no shared pages), no bonus: the reranker decides the order
  always  every question with a scope gets that extra search, no label (no LLM call)

Case sets (answerable questions; --split dev to inspect, --split test once, totals only):
  page      page-style questions, no asker context: a scope only when the question names one
  student   student questions with their own context (Year 2 Block B, November)
  counter   every question of those two whose answer is on a SHARED page, asked with a block in front
            ("Year 1 Block C: <question>"), rotating over the 10 segments: the shared page must stay in the top 5
  dir       the behavioural suite's "what do we have next block?" / "what did we do last block?" (18): the top result
            must be a page of that block (templates: the same cases in both splits)

Rule, fixed before the run (also in evals/README.md, Phase 4):
  1. An arm passes on dev if page, student and counter each lose at most 1 hit@5 against off (one question is the
     noise level at 17-28 questions) and student + dir together gain at least 3 hit@5.
  2. If both pass, "always" (no LLM call) is chosen unless "label" keeps at least 2 more counter hit@5.
  3. The chosen arm runs once on test, totals only: page, student and counter lose at most 1 hit@5 each.

Run:  uv run python evals/block_search_eval.py --name bs1                (dev; ask the student first: GPU + LLM)
      uv run python evals/block_search_eval.py --name bs1_test --split test
Writes evals/results/<name>_blocksearch.jsonl (per case, git-ignored) and <name>_blocksearch_summary.json.
"""

import argparse
import json
import statistics
import time
from datetime import date
from pathlib import Path

import behavioral
import run_eval
from ragapp import config
from ragapp.cleaning import clean
from ragapp.colbert import load_colbert
from ragapp.documents import load_documents
from ragapp.intent import asker_line, classify
from ragapp.retrieve import CourseRetriever, filter_for
from ragapp.rewrite import search_queries
from ragapp.student import StudentContext

EVALS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALS_DIR / "results"
SETS = ("page", "student", "counter", "dir")
ARMS = ("off", "label", "always")
COUNTER_SCOPES = [("Year1", "BlockA"), ("Year1", "BlockB"), ("Year1", "BlockC"), ("Year1", "BlockD"),
                  ("Year2", "BlockA"), ("Year2", "BlockB"), ("Year2", "BlockC"), ("Year2", "BlockD"),
                  ("Year3", "Semester1"), ("Year3", "Semester2")]
TOP = 10  # chunks kept per arm; hits are scored on the first 5


def readable(year: str, block: str) -> str:
    """('Year1', 'BlockC') -> 'Year 1 Block C'; ('Year3', 'Semester1') -> 'Year 3 Semester 1'."""
    return f"Year {year[-1]} {block[:-1]} {block[-1]}"


def counter_cases(items: list[dict], page_year: dict[str, str]) -> list[dict]:
    """Answerable questions whose every answer page is shared (no year), with a block put in front."""
    shared = [i for i in items if i["source_ids"] and all(not page_year.get(s, "") for s in i["source_ids"])]
    cases = []
    for n, item in enumerate(shared):
        year, block = COUNTER_SCOPES[n % len(COUNTER_SCOPES)]
        cases.append({**item, "id": f"counter-{item['id']}", "set": "counter", "user_context": None,
                      "question": f"{readable(year, block)}: {item['question']}"})
    return cases


def build_cases(split: str) -> list[dict]:
    corpus = load_documents(config.CORPUS_PATH)
    page_year = {d.id: d.metadata.get("year", "") for d in corpus}
    duplicate_of = clean(corpus).duplicate_of

    def answerable(name: str) -> list[dict]:
        rows = [json.loads(line) for line in (EVALS_DIR / name).read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in rows if r.get("split") == split and r["source_ids"]]

    page = [{**r, "set": "page", "user_context": None} for r in answerable("golden_set.jsonl")]
    student = [{**r, "set": "student"} for r in answerable("golden_student.jsonl")]
    cases = page + student + counter_cases(page + student, page_year)
    for case in cases:
        case["sources"] = list(dict.fromkeys(duplicate_of.get(s, s) for s in case["source_ids"]))
        ctx = run_eval.student_for(case, "none", {})
        case["context"] = [str(ctx.today), ctx.year, ctx.block] if ctx else None
    for c in behavioral.make_cases():
        if c["family"] in ("dir_next", "dir_last"):
            cases.append({"id": c["id"], "set": "dir", "question": c["question"], "target": c["gold"]["target"],
                          "context": [c["today"], c["year"], c["block"]]})
    return cases


def _as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def in_segment(chunk: dict, target: list[str]) -> bool:
    return target[0] in _as_list(chunk.get("year", "")) and target[1] in _as_list(chunk.get("block", ""))


def hits(case: dict, ranked: list[dict]) -> tuple[bool, bool]:
    """(hit@1, hit@5) of one case."""
    if case["set"] == "dir":
        return bool(ranked) and in_segment(ranked[0], case["target"]), any(in_segment(c, case["target"]) for c in ranked[:5])
    rank = next((r for r, c in enumerate(ranked, start=1) if c["doc_id"] in case["sources"]), None)
    return rank == 1, rank is not None and rank <= 5


def score(rows: list[dict], arm: str) -> dict:
    out = {s: {"n": 0, "hit@1": 0, "hit@5": 0} for s in SETS}
    for row in rows:
        at1, at5 = row["hits"][arm]
        out[row["set"]]["n"] += 1
        out[row["set"]]["hit@1"] += at1
        out[row["set"]]["hit@5"] += at5
    return out


def passes(arm: dict, off: dict, gain_needed: int | None) -> bool:
    """Rule 1 (dev, gain_needed=3) or rule 3 (test, gain_needed=None)."""
    no_loss = all(arm[s]["hit@5"] >= off[s]["hit@5"] - 1 for s in ("page", "student", "counter"))
    if gain_needed is None:
        return no_loss
    gain = sum(arm[s]["hit@5"] - off[s]["hit@5"] for s in ("student", "dir"))
    return no_loss and gain >= gain_needed


def choose(scores: dict) -> str | None:
    """Rules 1 and 2."""
    ok = [a for a in ("label", "always") if passes(scores[a], scores["off"], 3)]
    if not ok:
        return None
    if ok == ["label", "always"]:
        return "label" if scores["label"]["counter"]["hit@5"] - scores["always"]["counter"]["hit@5"] >= 2 else "always"
    return ok[0]


def run(name: str, split: str) -> None:
    load_colbert()
    cases = build_cases(split)
    keep = ("doc_id", "chunk_index", "year", "block")
    rows, label_times = [], []
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}_blocksearch.jsonl", "w", encoding="utf-8") as f:
        for n, case in enumerate(cases, start=1):
            ctx = case["context"]
            student = StudentContext(date.fromisoformat(ctx[0]), ctx[1], ctx[2]) if ctx else None
            year_, block_, today = (student.year, student.block, student.today) if student else (None, None, None)
            scope = filter_for(case["question"], year_, block_, today)
            queries = search_queries(case["question"], student)  # the same queries for every arm
            label = None
            if scope[0]:  # only a question with a scope can be about a block
                started = time.perf_counter()
                label = classify(case["question"], asker_line(year_, block_, today))
                label_times.append(time.perf_counter() - started)

            def ranked(block_search: bool) -> list[dict]:
                docs = CourseRetriever(queries=queries, k=TOP, student=student, block_search=block_search).invoke(case["question"])
                return [{k: d.metadata.get(k) for k in keep} for d in docs]

            plain = ranked(False)
            extra = ranked(True) if scope[0] else plain
            lists = {"off": plain, "always": extra, "label": extra if label == "block" else plain}
            row = {"id": case["id"], "set": case["set"], "question": case["question"], "scope": scope, "label": label,
                   "queries": queries, "ranked": lists, "hits": {a: hits(case, lists[a]) for a in ARMS}}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {n}/{len(cases)}  {case['id']}", end="\r", flush=True)
    scores = {a: score(rows, a) for a in ARMS}
    summary = {
        "split": split, "cases": len(rows), "scores": scores,
        "labels": {lab: sum(r["label"] == lab for r in rows) for lab in ("block", "general", None)},
        "labels_by_set": {s: {lab: sum(r["label"] == lab for r in rows if r["set"] == s) for lab in ("block", "general")}
                          for s in SETS},
        "median_label_s": round(statistics.median(label_times), 2) if label_times else None,
    }
    if split == "dev":
        summary["passes"] = {a: passes(scores[a], scores["off"], 3) for a in ("label", "always")}
        summary["chosen"] = choose(scores)
    else:
        # only the arm dev chose counts (rule 3); both are shown
        summary["passes"] = {a: passes(scores[a], scores["off"], None) for a in ("label", "always")}
    (RESULTS_DIR / f"{name}_blocksearch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print()
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    run(args.name, args.split)


if __name__ == "__main__":
    main()
