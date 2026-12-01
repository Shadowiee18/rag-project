"""The course map's page -uses-> module links, read by an LLM that may only pick from the fixed module list.

Why an LLM: which modules a block uses is written only on the block's own pages ("Knowledge Modules", "Week N",
sprint plans, task lists), in no fixed format. Plain name matching fails: module names are common phrases
("Business Understanding", "Deep Learning") and some modules have near-identical names (four MLOps folders).
The LLM reads each scope page (block, semester, project brief, year page) and answers only with codes from the
module list (course_links_prompt.md), each with a quote from the page.

How it is checked, without a person reviewing items:
  - every pick must be a code from the list, and its quote must be found in the page; anything else is dropped
    and counted;
  - two blind labellers: each sees the module list in its own shuffled order with its own codes, never the other's
    answers. Use two different models (e.g. the BUas qwen3.8-27b and the local qwen3:8b): one model agreeing with
    itself shows consistency, not truth;
  - agreement is reported (per page and per scope); only the pairs they disagree on go to a third labeller, and
    the majority decides.

Cost: one LLM call per window (WINDOW_CHARS) of every scope page: the 81 scope pages are ~1.15M characters, so
~200 calls per labeller. Module pages are never read. At 5M pages: linear in the scope (structure) pages only, which
stay a small share of a site; but a list of thousands of modules no longer fits in the prompt, so a search over
the module names and titles would pick ~30 candidates per window first (not built: 35 modules fit).

Run (when the BUas server is back; the local model only with the student's go-ahead, it uses the GPU):
  uv run python -m ragapp.course_links label A --backend buas --model qwen3.8-27b
  uv run python -m ragapp.course_links label B --backend ollama --model qwen3:8b
  uv run python -m ragapp.course_links agreement A B
  uv run python -m ragapp.course_links label C --backend ... --model ... --disputed A B
  uv run python -m ragapp.course_links apply A B C
  uv run python -m ragapp.course_links verify G --backend lecturer --model <a model that did not vote> --labellers A B C
  uv run python -m ragapp.course_links audit H --backend ... --model <neither a labeller nor the verifier> --labellers A B C
Replies are saved per labeller in data/course_map/labels/<name>.jsonl (git-ignored), so a stopped run resumes.
"""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from string import Template

from ragapp import config
from ragapp.course_map import CourseMap, Link
from ragapp.ingest import readable

PROMPT = Template((Path(__file__).with_name("course_links_prompt.md")).read_text(encoding="utf-8"))
LABELS_DIR = config.COURSE_MAP_DIR / "labels"
WINDOW_CHARS = 6000  # page text per call: with the module list and instructions about 5k tokens, inside Ollama's 8k
MENU_TITLES = 8  # page titles shown per module, to tell similar module names apart
NOT_JSON = "reply is not the asked JSON"  # such a part counts as unanswered: the next run asks again


TEMPORARY = {404, 429, 500, 502, 503, 504}  # the lecturer's server answers 404 while it swaps a model in


def with_retries(call, tries: int = 4, wait: float = 15.0):
    """call(), tried again after `wait` seconds when the server answers with a temporary error status; after
    `tries` attempts (or on any other error) the error is raised, never hidden."""
    for attempt in range(tries):
        try:
            return call()
        except Exception as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status not in TEMPORARY or attempt == tries - 1:
                raise
            print(f"  server answered {status}; trying again in {wait:.0f} s", flush=True)
            time.sleep(wait)


def windows(text: str, size: int = WINDOW_CHARS) -> list[str]:
    """The page in parts of at most `size` characters, cut between paragraphs (a longer paragraph is cut in it)."""
    pieces = [para[i:i + size] for para in text.split("\n\n") for i in range(0, len(para), size)]
    parts, current = [], ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > size:
            parts.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current.strip():
        parts.append(current)
    return parts


def module_menu(course_map: CourseMap, titles: dict[str, str], seed: str) -> list[tuple[str, str, str]]:
    """(code, module id, line shown to the labeller) per module, in an order and with codes of the labeller's own
    (seed = its name), so two labellers never share positions or codes."""
    modules = sorted(course_map.modules)
    random.Random(seed).shuffle(modules)
    menu = []
    for number, module_id in enumerate(modules, start=1):
        module = course_map.modules[module_id]
        shown = [titles.get(p, "") for p in module.pages if p != module.index_page][:MENU_TITLES]
        line = f"{module.title} (folder {module_id}; pages: {'; '.join(t for t in shown if t) or 'none'})"
        menu.append((f"M{number:02d}", module_id, line))
    return menu


def scope_words(scope_ids: list[str]) -> str:
    """['Year2/BlockB'] -> 'Year 2 Block B'."""
    return " and ".join(" ".join(readable(part) for part in s.split("/")) for s in scope_ids)


def build_prompt(scopes: list[str], title: str, part: int, parts: int, menu: list[tuple[str, str, str]],
                 text: str) -> str:
    return PROMPT.substitute(scope=scope_words(scopes), title=title, part=part, parts=parts, text=text,
                             menu="\n".join(f"{code}: {line}" for code, _, line in menu))


def normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def parse_reply(reply: str, codes: dict[str, str], text: str) -> tuple[list[dict], list[str]]:
    """The picks in a reply: [{'module', 'quote', 'found'}] (found: the quote is in the text), and what was wrong.
    Unknown codes are dropped and counted; a module picked twice keeps its first quote."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None
    if not (isinstance(data, dict) and "modules" in data) and (match := re.search(r"\[.*\]", reply, re.DOTALL)):
        # the list alone, without its {"modules": ...} wrapper
        try:
            data = {"modules": json.loads(match.group(0))}
        except json.JSONDecodeError:
            pass
    if not isinstance(data, dict) or not isinstance(data.get("modules"), list):
        return [], [NOT_JSON]
    picks, errors, seen = [], [], set()
    for item in data["modules"]:
        code = item.get("code") if isinstance(item, dict) else None
        if code not in codes:
            errors.append(f"not a module code: {code!r}")
            continue
        if codes[code] in seen:
            continue
        seen.add(codes[code])
        quote = str(item.get("quote") or "")
        picks.append({"module": codes[code], "quote": quote,
                      "found": bool(normalise(quote)) and normalise(quote) in normalise(text)})
    return picks, errors


def labels_path(name: str) -> Path:
    return LABELS_DIR / f"{name}.jsonl"


def read_rows(name: str) -> list[dict]:
    path = labels_path(name)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def scope_pages(course_map: CourseMap) -> list[str]:
    return sorted({page for scope in course_map.scopes.values() for page in scope.pages})


def label(name: str, backend: str, model: str, course_map: CourseMap, docs: dict, only_pages: set[str] | None = None,
          invoke=None) -> int:
    """Label every window of every scope page (or only_pages) that this labeller has not answered yet.
    invoke(prompt) -> reply text; default: the chosen chat model. Returns the number of new calls."""
    if invoke is None:
        from ragapp.llm import chat_model_for
        chat = chat_model_for(backend, model)

        def invoke(prompt: str) -> str:
            return with_retries(lambda: chat.invoke([{"role": "user", "content": prompt}]).content)

    titles = {doc_id: doc.metadata.get("title", "") for doc_id, doc in docs.items()}
    menu = module_menu(course_map, titles, seed=name)
    codes = {code: module_id for code, module_id, _ in menu}
    done = {row["key"] for row in read_rows(name) if NOT_JSON not in row["errors"]}
    path = labels_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    calls = 0
    for page in scope_pages(course_map):
        if only_pages is not None and page not in only_pages:
            continue
        doc = docs[page]
        parts = windows(doc.text)
        for number, text in enumerate(parts, start=1):
            prompt = build_prompt(course_map.scopes_of_page(page), titles[page], number, len(parts), menu, text)
            key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:16]
            if key in done:
                continue
            started = time.perf_counter()
            reply = invoke(prompt)
            picks, errors = parse_reply(reply, codes, text)
            row = {"page": page, "part": number, "parts": len(parts), "key": key, "backend": backend,
                   "model": model, "seconds": round(time.perf_counter() - started, 1), "reply": reply,
                   "picks": picks, "errors": errors}
            with path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            calls += 1
            print(f"  {name}: {page} part {number}/{len(parts)}: {len(picks)} picks {errors or ''}", flush=True)
    return calls


def decisions(rows: list[dict]) -> tuple[dict[str, dict[str, str]], set[str]]:
    """{page: {module: quote}} from a labeller's rows: a page uses a module when any part of it picked the module
    with a quote found in the text. Also the pages whose every part was answered with readable JSON (only those
    are compared)."""
    uses: dict[str, dict[str, str]] = {}
    parts_seen: dict[str, set[int]] = {}
    parts_total: dict[str, int] = {}
    for row in rows:
        parts_total[row["page"]] = row["parts"]
        if NOT_JSON in row["errors"]:
            continue  # unanswered (a later row may answer it)
        parts_seen.setdefault(row["page"], set()).add(row["part"])
        for pick in row["picks"]:
            if pick["found"]:
                uses.setdefault(row["page"], {}).setdefault(pick["module"], pick["quote"])
    complete = {page for page, seen in parts_seen.items() if len(seen) == parts_total[page]}
    return uses, complete


def compare(a: dict[str, set], b: dict[str, set], items: list[str], modules: list[str]) -> dict:
    """Agreement of two labellers on every (item, module) pair: counts, Cohen's kappa (agreement beyond chance),
    and positive agreement (how far their 'uses' answers overlap; the many 'neither' pairs do not count)."""
    both = a_only = b_only = neither = 0
    for item in items:
        for module in modules:
            x, y = module in a.get(item, ()), module in b.get(item, ())
            both += x and y
            a_only += x and not y
            b_only += y and not x
            neither += not x and not y
    n = both + a_only + b_only + neither
    if n == 0:
        return {"pairs": 0}
    observed = (both + neither) / n
    chance = ((both + a_only) * (both + b_only) + (neither + b_only) * (neither + a_only)) / n / n
    kappa = (observed - chance) / (1 - chance) if chance < 1 else 1.0
    yes = 2 * both + a_only + b_only
    return {"pairs": n, "both": both, "first_only": a_only, "second_only": b_only, "neither": neither,
            "kappa": round(kappa, 3), "positive_agreement": round(2 * both / yes, 3) if yes else 1.0}


def by_scope(uses: dict[str, dict], course_map: CourseMap, pages: set[str]) -> dict[str, set[str]]:
    """Page decisions -> scope decisions: a scope uses a module when one of its (compared) pages does."""
    scopes: dict[str, set[str]] = {}
    for page in pages:
        for scope in course_map.scopes_of_page(page):
            scopes.setdefault(scope, set()).update(uses.get(page, {}))
    return scopes


def disputed_pages(first: str, second: str) -> set[str]:
    (a, done_a), (b, done_b) = decisions(read_rows(first)), decisions(read_rows(second))
    return {page for page in done_a & done_b if set(a.get(page, {})) != set(b.get(page, {}))}


def agreement(first: str, second: str, course_map: CourseMap) -> dict:
    rows_a, rows_b = read_rows(first), read_rows(second)
    (a, done_a), (b, done_b) = decisions(rows_a), decisions(rows_b)
    pages = done_a & done_b
    modules = sorted(course_map.modules)
    report = {"labellers": {name: {"model": rows[0]["model"] if rows else None, "calls": len(rows),
                                   "format_errors": sum(bool(r["errors"]) for r in rows),
                                   "picks_quote_not_found": sum(not p["found"] for r in rows for p in r["picks"])}
                            for name, rows in ((first, rows_a), (second, rows_b))},
              "pages_compared": len(pages), "pages_missing": len(set(scope_pages(course_map)) - pages),
              "per_page": compare({p: set(a.get(p, {})) for p in pages}, {p: set(b.get(p, {})) for p in pages},
                                  sorted(pages), modules),
              "per_scope": compare(by_scope(a, course_map, pages), by_scope(b, course_map, pages),
                                   sorted(course_map.scopes), modules)}
    return report


def final_links(first: str, second: str, third: str | None) -> tuple[list[Link], int]:
    """Links both labellers agree on, plus disputed pairs the third labeller says yes to (2 of 3).
    Returns the links and how many disputed pairs are still open (no third answer for their page)."""
    (a, done_a), (b, done_b) = decisions(read_rows(first)), decisions(read_rows(second))
    c, done_c = decisions(read_rows(third)) if third else ({}, set())
    links, open_pairs = [], 0
    for page in sorted(done_a & done_b):
        for module in sorted(set(a.get(page, {})) | set(b.get(page, {}))):
            votes = [quotes[module] for quotes in (a.get(page, {}), b.get(page, {})) if module in quotes]
            if len(votes) == 2:
                links.append(Link(page, module, votes[0]))
            elif page not in done_c:
                open_pairs += 1
            elif module in c.get(page, {}):
                links.append(Link(page, module, votes[0]))
    return links, open_pairs


AUDIT_PROMPT = Template((Path(__file__).with_name("course_links_audit_prompt.md")).read_text(encoding="utf-8"))
RESULTS = config.PROJECT_ROOT / "evals" / "results"  # numbers only: committed
AUDIT_TITLES = 40  # the auditor sees (up to) all of a module's page titles: one module, so there is room


def audit_sample(course_map: CourseMap, labellers: list[str], kept_n: int, dropped_n: int,
                 seed: int = 0) -> tuple[list[dict], dict]:
    """A random sample of kept links (the vote said yes) and of dropped candidates (the first or second labeller
    picked it with a quote found in the page, the vote said no), each with the page part its quote is in.
    Shuffled together: the auditor sees both kinds the same way and is never told the vote.
    Also returns how many of each kind there are (the populations the rates are estimated for)."""
    evidence: dict[tuple[str, str], tuple[int, str]] = {}
    candidates = set()
    for index, name in enumerate(labellers):
        for row in read_rows(name):
            for pick in row["picks"]:
                if pick["found"]:
                    pair = (row["page"], pick["module"])
                    evidence.setdefault(pair, (row["part"], pick["quote"]))
                    if index < 2:
                        candidates.add(pair)
    compared = decisions(read_rows(labellers[0]))[1] & decisions(read_rows(labellers[1]))[1]
    kept = sorted((link.page, link.module) for link in course_map.links)
    dropped = sorted(pair for pair in candidates if pair[0] in compared and pair not in set(kept))
    rng = random.Random(seed)
    chosen = ([("kept", pair) for pair in rng.sample(kept, min(kept_n, len(kept)))]
              + [("dropped", pair) for pair in rng.sample(dropped, min(dropped_n, len(dropped)))])
    rng.shuffle(chosen)
    items = [{"kind": kind, "page": page, "module": module, "part": evidence[(page, module)][0],
              "quote": evidence[(page, module)][1]} for kind, (page, module) in chosen]
    return items, {"kept": len(kept), "dropped": len(dropped)}


def audit_prompt(item: dict, course_map: CourseMap, docs: dict) -> str:
    module = course_map.modules[item["module"]]
    titles = [docs[p].metadata.get("title", "") for p in module.pages if p in docs][:AUDIT_TITLES]
    doc = docs[item["page"]]
    return AUDIT_PROMPT.substitute(
        module=module.title, folder=module.id, titles="\n".join(f"- {t}" for t in titles if t) or "- none",
        scope=scope_words(course_map.scopes_of_page(item["page"])), title=doc.metadata.get("title", ""),
        quote=item["quote"], text=windows(doc.text)[item["part"] - 1])


def parse_verdict(reply: str) -> tuple[str | None, str]:
    """('yes' | 'no' | None when unreadable, the reason)."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    verdict = str(data.get("verdict", "")).strip().lower() if isinstance(data, dict) else ""
    if not verdict and (found := re.search(r'"verdict"\s*:\s*"(yes|no)"', reply, re.IGNORECASE)):
        # JSON broken further on (e.g. unescaped quotes in the reason): the verdict itself is still clear
        return found.group(1).lower(), ""
    return (verdict if verdict in ("yes", "no") else None), str(data.get("reason", "")) if verdict else ""


def audit(name: str, backend: str, model: str, items: list[dict], course_map: CourseMap, docs: dict,
          invoke=None) -> int:
    """Ask the auditor about every sampled item it has not answered yet (saved in labels/audit_<name>.jsonl)."""
    if invoke is None:
        from ragapp.llm import chat_model_for
        chat = chat_model_for(backend, model)

        def invoke(prompt: str) -> str:
            return with_retries(lambda: chat.invoke([{"role": "user", "content": prompt}]).content)

    path = labels_path(f"audit_{name}")
    done = {row["key"] for row in read_rows(f"audit_{name}") if row["verdict"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    calls = 0
    for item in items:
        prompt = audit_prompt(item, course_map, docs)
        key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:16]
        if key in done:
            continue
        reply = invoke(prompt)
        verdict, reason = parse_verdict(reply)
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({**item, "key": key, "model": model, "reply": reply, "verdict": verdict,
                                  "reason": reason}, ensure_ascii=False) + "\n")
        calls += 1
        print(f"  audit {name}: {item['kind']:7} {item['page'][:40]} -> {item['module']}: {verdict}", flush=True)
    return calls


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a rate of k in n (Wilson's: stays inside 0-1 and works for small n)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def audit_report(rows: list[dict], populations: dict) -> dict:
    """Per kind: how often the auditor disagrees with the vote. Kept links it says 'no' to estimate the share of wrong
    links; dropped candidates it says 'yes' to estimate the share of links the vote missed. One answer per item (the
    last readable one)."""
    latest = {}
    for row in rows:
        if row["verdict"]:
            latest[(row["kind"], row["page"], row["module"])] = row
    unreadable = {(r["kind"], r["page"], r["module"]) for r in rows if not r["verdict"]} - set(latest)
    report = {}
    for kind, disagree in (("kept", "no"), ("dropped", "yes")):
        answered = [r for (k, _, _), r in latest.items() if k == kind]
        k = sum(r["verdict"] == disagree for r in answered)
        report[kind] = {"population": populations.get(kind), "sampled": len(answered),
                        "unreadable": sum(1 for u in unreadable if u[0] == kind),
                        "auditor_disagrees": k, "rate": round(k / len(answered), 3) if answered else None,
                        "ci95": wilson(k, len(answered))}
    return report


def verify(name: str, backend: str, model: str, course_map: CourseMap, docs: dict, labellers: list[str],
           invoke=None) -> tuple[list[Link], dict]:
    """The verify step after the vote: the verifier answers the audit's yes/no question for every kept link, and a
    link stays only when it says yes. It only removes: a dropped candidate never comes back on its word alone.
    An answer it cannot give (unreadable twice) keeps the vote's decision, and is counted.
    Answers are shared with an audit by the same name and model (same prompt -> same saved answer)."""
    items, _ = audit_sample(course_map, labellers, kept_n=len(course_map.links), dropped_n=0)
    audit(name, backend, model, items, course_map, docs, invoke)
    verdicts = {(r["page"], r["module"]): r["verdict"] for r in read_rows(f"audit_{name}") if r["verdict"]}
    kept = [link for link in course_map.links if verdicts.get((link.page, link.module)) != "no"]
    stats = {"verifier": model, "links_before": len(course_map.links), "links_after": len(kept),
             "rejected": len(course_map.links) - len(kept),
             "unanswered_kept": sum((link.page, link.module) not in verdicts for link in course_map.links)}
    return kept, stats


def main() -> None:
    from ragapp.ingest import load_corpus

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("label", help="label the scope pages with one labeller")
    run.add_argument("name")
    run.add_argument("--backend", choices=["buas", "lecturer", "ollama"], required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--disputed", nargs=2, metavar=("FIRST", "SECOND"),
                     help="only the pages these two labellers disagree on (the third labeller)")
    agree = commands.add_parser("agreement", help="how far two labellers agree")
    agree.add_argument("names", nargs=2)
    apply = commands.add_parser("apply", help="write the agreed links (and the third labeller's votes) into the map")
    apply.add_argument("names", nargs="+")
    check = commands.add_parser("audit", help="an auditor model checks a random sample of kept and dropped links")
    check.add_argument("name")
    check.add_argument("--backend", choices=["buas", "lecturer", "ollama"], required=True)
    check.add_argument("--model", required=True)
    check.add_argument("--labellers", nargs="+", required=True, help="the labellers the links came from, A B C")
    check.add_argument("--kept", type=int, default=100)
    check.add_argument("--dropped", type=int, default=100)
    ver = commands.add_parser("verify", help="after apply: keep only the links a verifier model says yes to")
    ver.add_argument("name")
    ver.add_argument("--backend", choices=["buas", "lecturer", "ollama"], required=True)
    ver.add_argument("--model", required=True)
    ver.add_argument("--labellers", nargs="+", required=True)
    args = parser.parse_args()

    course_map = CourseMap.load()
    if args.command == "label":
        docs = {d.id: d for d in load_corpus()}
        only = disputed_pages(*args.disputed) if args.disputed else None
        print(f"{label(args.name, args.backend, args.model, course_map, docs, only)} new calls -> "
              f"{labels_path(args.name)}")
    elif args.command == "agreement":
        print(json.dumps(agreement(*args.names, course_map), indent=1))
    elif args.command == "audit":
        docs = {d.id: d for d in load_corpus()}
        items, populations = audit_sample(course_map, args.labellers, args.kept, args.dropped)
        print(f"{audit(args.name, args.backend, args.model, items, course_map, docs)} new calls")
        summary = {"auditor": args.model, "labellers": args.labellers, "seed": 0,
                   **audit_report(read_rows(f"audit_{args.name}"), populations)}
        (RESULTS / f"course_links_audit_{args.name}_summary.json").write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1))
    elif args.command == "verify":
        docs = {d.id: d for d in load_corpus()}
        course_map.links, stats = verify(args.name, args.backend, args.model, course_map, docs, args.labellers)
        course_map.save()
        stats |= {"scope_module_edges": sum(len(course_map.modules_used_by(s)) for s in course_map.scopes),
                  "module_pages_with_inherited_scopes": sum(
                      bool(course_map.inherited_scopes(p)) for m in course_map.modules.values() for p in m.pages)}
        (RESULTS / "course_links_verify_summary.json").write_text(json.dumps(stats, indent=1) + "\n",
                                                                 encoding="utf-8")
        print(json.dumps(stats, indent=1))
    else:
        first, second, *rest = args.names
        links, open_pairs = final_links(first, second, rest[0] if rest else None)
        course_map.links = links
        course_map.save()
        summary = agreement(first, second, course_map) | {
            "third_labeller": rest[0] if rest else None, "links": len(links), "disputed_pairs_open": open_pairs,
            "scope_module_edges": sum(len(course_map.modules_used_by(s)) for s in course_map.scopes),
            "module_pages_with_inherited_scopes": sum(
                bool(course_map.inherited_scopes(p)) for m in course_map.modules.values() for p in m.pages)}
        (RESULTS / "course_links_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
