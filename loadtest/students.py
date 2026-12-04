"""Load test: N students asking at the same time, against a running copy of the app whose LLM is the fake
(fake_llm.py), so no call reaches the shared BUas server.

Each simulated student has their own invite code and asks again as soon as their answer is done (no time to read it:
the worst case for N students). After a 503 they wait its Retry-After, as the message tells a student to. Each level
of N runs for --seconds; per level it reports how many questions were answered or refused, the 50th and 95th
percentile of the time to the whole answer and to its first word, and the most LLM calls the fake answered at once.

--url can name several copies of the API (comma-separated): student i asks copy i mod n, an even share for each,
as the proxy's round robin gives. With --unique every question is new (a number is added to it), so the query
expansion is never taken from the cache (expansion_cache.py) and every question makes all its LLM calls.

    uv run python loadtest/students.py --url http://localhost:18000 --codes codes.txt --questions questions.txt \
        --fake http://localhost:8099 --users 1,2,4,8,16 --seconds 60 --out evals/results/loadtest_summary.json
"""

import argparse
import asyncio
import itertools
import json
import random
import secrets
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class Result:
    # "answered", or the HTTP status that refused it ("503", "429", ...), "error" (a stream error), or "disconnected"
    # (the connection failed before a whole answer: no status, or the stream cut off)
    outcome: str
    total_s: float  # until the whole answer (or the refusal)
    first_word_s: float | None = None  # until its first piece of text
    retry_after: int = 0


async def ask(client: httpx.AsyncClient, url: str, code: str, question: str) -> Result:
    """One question to POST /ask/stream, timed. A failed connection is a result too, not the end of the test."""
    started = time.monotonic()
    try:
        return await _ask(client, url, code, question, started)
    except httpx.TransportError:
        return Result("disconnected", time.monotonic() - started)


async def _ask(client: httpx.AsyncClient, url: str, code: str, question: str, started: float) -> Result:
    first = None
    body = {"q": question, "year": "Year2"}  # with a year, a new student is not asked for it first (409)
    async with client.stream("POST", f"{url}/ask/stream", json=body, headers={"X-Invite-Code": code}) as response:
        if response.status_code != 200:
            await response.aread()
            return Result(str(response.status_code), time.monotonic() - started,
                          retry_after=int(response.headers.get("Retry-After", 0)))
        async for line in response.aiter_lines():
            event = json.loads(line)
            if event["type"] == "token" and first is None:
                first = time.monotonic() - started
            elif event["type"] in ("done", "error"):
                outcome = "answered" if event["type"] == "done" else "error"
                return Result(outcome, time.monotonic() - started, first)
    return Result("error", time.monotonic() - started, first)  # the stream ended without done or error


async def student(client, url: str, code: str, questions, until: float, results: list[Result]) -> None:
    while time.monotonic() < until:
        result = await ask(client, url, code, next(questions))
        results.append(result)
        if result.retry_after:  # and up to a second more, as a person does: not all at the same millisecond
            await asyncio.sleep(result.retry_after + random.random())


def percentile(values: list[float], p: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 2)
    return round(statistics.quantiles(values, n=100, method="inclusive")[p - 1], 2)


def summarize(users: int, results: list[Result], seconds: float) -> dict:
    answered = [r for r in results if r.outcome == "answered"]
    totals = [r.total_s for r in answered]
    firsts = [r.first_word_s for r in answered if r.first_word_s is not None]
    outcomes: dict[str, int] = {}
    for r in results:
        outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
    return {
        "users": users,
        "questions": len(results),
        "outcomes": dict(sorted(outcomes.items())),
        "refused_share": round(1 - len(answered) / len(results), 3) if results else None,
        "answers_per_minute": round(len(answered) * 60 / seconds, 1),
        "answer_s": {"p50": percentile(totals, 50), "p95": percentile(totals, 95)},
        "first_word_s": {"p50": percentile(firsts, 50), "p95": percentile(firsts, 95)},
    }


async def level(urls: list[str], codes: list[str], questions, users: int, seconds: float) -> dict:
    """`users` students for `seconds`; student i asks urls[i % len(urls)]."""
    results: list[Result] = []
    until = time.monotonic() + seconds
    limits = httpx.Limits(max_connections=None)  # one open stream per student, however many (httpx's default: 100)
    async with httpx.AsyncClient(timeout=300, limits=limits) as client:
        await asyncio.gather(*(student(client, urls[i % len(urls)], codes[i], questions, until, results)
                               for i in range(users)))
    return summarize(users, results, seconds)


def numbered(questions: list[str]):
    """The questions again and again, each time with a new number and this run's own random tag, so no two are the
    same, also not as a question of an earlier run (the expansion cache keeps those for 30 days)."""
    run = secrets.token_hex(3)
    for n, question in enumerate(itertools.cycle(questions), 1):
        yield f"{question} ({run}-{n})"


def read_questions(path: Path) -> list[str]:
    """One question per line, or JSON lines with a "question" field."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line)["question"] if line.startswith("{") else line for line in lines]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True,
                        help="the app (a test copy whose LLM is the fake); several copies: comma-separated")
    parser.add_argument("--codes", type=Path, required=True, help="invite codes, one per line: one per student")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--fake", required=True, help="the fake LLM server, for its counts")
    parser.add_argument("--users", default="1,2,4,8,16")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--unique", action="store_true", help="no question twice (no expansion cache hits)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    codes = args.codes.read_text(encoding="utf-8").split()
    levels = [int(n) for n in args.users.split(",")]
    if max(levels) > len(codes):
        parser.error(f"{max(levels)} students need {max(levels)} codes; the file has {len(codes)}")
    questions = (numbered if args.unique else itertools.cycle)(read_questions(args.questions))
    summaries = []
    for users in levels:
        httpx.delete(f"{args.fake}/stats")
        summary = asyncio.run(level(args.url.split(","), codes, questions, users, args.seconds))
        summary["llm_calls_at_once_max"] = httpx.get(f"{args.fake}/stats").json()["max_in_flight"]
        print(json.dumps(summary))
        summaries.append(summary)
    if args.out:
        args.out.write_text(json.dumps({"seconds_per_level": args.seconds, "levels": summaries}, indent=2) + "\n",
                            encoding="utf-8")


if __name__ == "__main__":
    main()
