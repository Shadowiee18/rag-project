"""Label the E0 questions with models (no Claude): where on the site is each question answered, if anywhere?

The questions (evals/drafts/e0/questions*.jsonl) are written blind: question, asker and date only, no answer.
Each labeller, per question:
  1. pick  sees the asker and the list of every page (id | title) and names up to 3 pages that may answer it;
           not our search, so the labels do not lean towards what the app already finds (e0_pick.md)
  2. read  every part (WINDOW_CHARS) of those pages: does this part answer it for this student and date, with a
           quote (e0_read.md); a quote must be found in the page, or the 'yes' is dropped
  3. label "answer" with the pages that had a found quote, or "dont_know" when none had
Two blind labellers (different models); a question is kept when they agree on the behaviour and, for answers,
share at least one page (the shared pages become its source_ids). Disputed questions go to a third labeller:
2 of 3 decide the behaviour, pages named by 2 of 3 are the sources. Not covered: "clarify" (more than one reading);
the labellers only see one reading.

Cost: per question and labeller 1 call + one per part of up to 3 pages (~10). At 5M pages the page list no longer
fits one prompt: a search would offer the candidates, with the bias towards our own retrieval that brings.

Run (server models; ask first):
  uv run python evals/e0_label.py label A --backend buas --model qwen3.8-27b
  uv run python evals/e0_label.py label B --backend lecturer --model llama3.3:70b-instruct-q5_K_M
  uv run python evals/e0_label.py agree A B          (agreement; disputed questions)
  uv run python evals/e0_label.py label C --backend lecturer --model gemma-4-31b --disputed A B
  uv run python evals/e0_label.py write A B C        (-> evals/golden_e0.jsonl, git-ignored; numbers to results)
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path
from string import Template

from ragapp.course_links import normalise, windows, with_retries
from ragapp.student import StudentContext, describe

EVALS = Path(__file__).resolve().parent
WORK = EVALS / "drafts" / "e0"
PICK = Template((EVALS / "e0_pick.md").read_text(encoding="utf-8"))
READ = Template((EVALS / "e0_read.md").read_text(encoding="utf-8"))
MAX_PAGES = 3


def asker(question: dict) -> str:
    ctx = question["user_context"]
    return describe(StudentContext(date.fromisoformat(ctx["today"]), ctx["year"], ctx["block"]))


def json_reply(reply: str) -> dict:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


def rows_path(name: str) -> Path:
    return WORK / "labels" / f"{name}.jsonl"


def read_rows(name: str) -> list[dict]:
    path = rows_path(name)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []


def ask(name: str, model: str, invoke, step: dict, prompt: str, cache: dict) -> str:
    """One call, saved under the prompt's hash (so a stopped run resumes and a repeat costs nothing)."""
    key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:16]
    if key in cache:
        return cache[key]
    reply = invoke(prompt)
    cache[key] = reply
    path = rows_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps({**step, "key": key, "model": model, "reply": reply}, ensure_ascii=False) + "\n")
    return reply


def label_one(name: str, model: str, invoke, question: dict, docs: dict, page_list: str, cache: dict) -> dict:
    who = asker(question)
    pick = json_reply(ask(name, model, invoke, {"id": question["id"], "step": "pick"},
                          PICK.substitute(asker=who, question=question["question"], pages=page_list), cache))
    pages = [p for p in pick.get("pages", []) if isinstance(p, str) and p in docs][:MAX_PAGES]
    evidence = {}
    for page in pages:
        parts = windows(docs[page].text)
        for number, text in enumerate(parts, start=1):
            prompt = READ.substitute(asker=who, question=question["question"], title=docs[page].metadata.get("title", ""),
                                     part=number, parts=len(parts), text=text)
            read = json_reply(ask(name, model, invoke, {"id": question["id"], "step": "read", "page": page,
                                                         "part": number}, prompt, cache))
            quote = str(read.get("quote") or "")
            if str(read.get("answers", "")).lower() == "yes" and normalise(quote) and normalise(quote) in normalise(text):
                evidence.setdefault(page, quote)
    return {"id": question["id"], "picked": pages, "behaviour": "answer" if evidence else "dont_know",
            "pages": sorted(evidence), "evidence": evidence}


def label(name: str, backend: str, model: str, questions: list[dict], docs: dict, invoke=None) -> list[dict]:
    if invoke is None:
        from ragapp.llm import chat_model_for
        chat = chat_model_for(backend, model)

        def invoke(prompt: str) -> str:
            return with_retries(lambda: chat.invoke([{"role": "user", "content": prompt}]).content)

    page_list = "\n".join(f"{d.id} | {d.metadata.get('title', '')}" for d in docs.values()
                          if d.metadata.get("page_type") != "template")
    cache = {row["key"]: row["reply"] for row in read_rows(name)}
    results = []
    for question in questions:
        results.append(label_one(name, model, invoke, question, docs, page_list, cache))
        print(f"  {name}: {question['id']} {results[-1]['behaviour']} {results[-1]['pages']}", flush=True)
    labels = WORK / "labels" / f"{name}_labels.jsonl"
    labels.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    return results


def read_labels(name: str) -> dict[str, dict]:
    path = WORK / "labels" / f"{name}_labels.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def agrees(a: dict, b: dict) -> bool:
    return a["behaviour"] == b["behaviour"] and (a["behaviour"] == "dont_know" or bool(set(a["pages"]) & set(b["pages"])))


def decide(labels: list[dict]) -> dict | None:
    """The agreed label of two (or 2 of 3) labellers, or None when there is no majority."""
    if len(labels) == 2 and not agrees(*labels):
        return None
    votes = [lab["behaviour"] for lab in labels]
    behaviour = max(set(votes), key=votes.count)
    if votes.count(behaviour) < 2:
        return None
    if behaviour == "dont_know":
        return {"behaviour": "dont_know", "pages": [], "evidence": {}}
    counts = {}
    for lab in labels:
        for page in lab["pages"]:
            counts[page] = counts.get(page, 0) + 1
    pages = sorted(p for p, n in counts.items() if n >= 2)
    if not pages:
        return None
    evidence = {p: next(lab["evidence"][p] for lab in labels if p in lab["evidence"]) for p in pages}
    return {"behaviour": "answer", "pages": pages, "evidence": evidence}


def main() -> None:
    from ragapp.ingest import load_corpus

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("label")
    run.add_argument("name")
    run.add_argument("--backend", choices=["buas", "lecturer", "ollama"], required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--questions", default=str(WORK / "questions_pilot.jsonl"))
    run.add_argument("--disputed", nargs=2, metavar=("FIRST", "SECOND"))
    agree = commands.add_parser("agree")
    agree.add_argument("names", nargs=2)
    write = commands.add_parser("write")
    write.add_argument("names", nargs="+")
    write.add_argument("--questions", default=str(WORK / "questions_pilot.jsonl"))
    args = parser.parse_args()

    if args.command == "label":
        questions = [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines()]
        if args.disputed:
            a, b = (read_labels(n) for n in args.disputed)
            questions = [q for q in questions if not agrees(a[q["id"]], b[q["id"]])]
        label(args.name, args.backend, args.model, questions, {d.id: d for d in load_corpus()})
    elif args.command == "agree":
        a, b = (read_labels(n) for n in args.names)
        same = [i for i in a if i in b and agrees(a[i], b[i])]
        print(json.dumps({"questions": len(a), "agree": len(same), "disputed": sorted(set(a) - set(same))}, indent=1))
    else:
        questions = [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines()]
        labels = [read_labels(n) for n in args.names]
        kept, stats = [], {"questions": len(questions), "kept": 0, "no_majority": 0, "answer": 0, "dont_know": 0}
        for q in questions:
            given = [lab[q["id"]] for lab in labels if q["id"] in lab]
            first_two = given[:2]
            final = decide(first_two) if len(first_two) == 2 and agrees(*first_two) else decide(given)
            if final is None:
                stats["no_majority"] += 1
                continue
            stats["kept"] += 1
            stats[final["behaviour"]] += 1
            kept.append({**q, "expected_behaviour": final["behaviour"], "source_ids": final["pages"],
                         "evidence": final["evidence"], "label": {"by": args.names, "how": "e0_label.py"}})
        (EVALS / "golden_e0.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept),
                                               encoding="utf-8")
        (EVALS / "results" / "e0_labels_summary.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    sys.exit(main())
