"""How many questions a second the embedding service embeds: the number capacity.py needs (EMBED_QUESTIONS_PER_MINUTE).

Sends what an answer sends (retrieve.py): one /api/embed request per question with its search queries (the question
and its expansion; the fake LLM's expansion here), from --clients requests at once, for --seconds. Prints questions a
second, the request times, and with --reference, how far the vectors are from those of a reference run (another
setup must give the same vectors as the one the index was built with).

    uv run python loadtest/embed_bench.py --url http://127.0.0.1:27434 --questions questions.jsonl --clients 16 \
        --seconds 30 --save ref.json          # then other setups with --reference ref.json
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

from ragapp import config
from students import read_questions

EXPANSION = "course study question"  # what fake_llm.py's expansion returns


def body(question: str, options: dict) -> dict:
    return {"model": config.EMBED_MODEL, "input": [question, EXPANSION], **({"options": options} if options else {})}


async def embed(client: httpx.AsyncClient, url: str, question: str, options: dict) -> list[list[float]]:
    response = await client.post(f"{url}/api/embed", json=body(question, options), timeout=120)
    response.raise_for_status()
    return response.json()["embeddings"]


async def run(url: str, questions: list[str], clients: int, seconds: float, options: dict) -> dict:
    times: list[float] = []
    failed = 0
    until = time.monotonic() + seconds
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=clients)) as client:
        async def worker(start: int) -> None:
            nonlocal failed
            i = start
            while time.monotonic() < until:
                began = time.monotonic()
                try:
                    await embed(client, url, questions[i % len(questions)], options)
                    times.append(time.monotonic() - began)
                except httpx.HTTPError:
                    failed += 1
                i += clients

        began = time.monotonic()
        await asyncio.gather(*(worker(n) for n in range(clients)))
        elapsed = time.monotonic() - began
    times.sort()
    return {"clients": clients, "questions": len(times), "failed": failed,
            "questions_per_second": round(len(times) / elapsed, 2),
            "request_p50_s": round(statistics.median(times), 3) if times else None,
            "request_p95_s": round(times[int(0.95 * (len(times) - 1))], 3) if times else None}


async def vectors(url: str, questions: list[str], options: dict) -> list[list[list[float]]]:
    async with httpx.AsyncClient() as client:
        return [await embed(client, url, question, options) for question in questions]


def largest_difference(a: list, b: list) -> float:
    """The largest difference between any two matching numbers of two vector lists."""
    return max(abs(x - y) for one, other in zip(a, b) for va, vb in zip(one, other) for x, y in zip(va, vb))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="the embedding service (Ollama's API)")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--clients", default="1,4,16,32", help="requests at once, one run each")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--num-thread", type=int, help="Ollama's num_thread option (default: its own choice)")
    parser.add_argument("--check", type=int, default=20, help="questions whose vectors are saved or compared")
    parser.add_argument("--save", type=Path, help="save the vectors of the first --check questions")
    parser.add_argument("--reference", type=Path, help="compare them with ones saved before")
    parser.add_argument("--out", type=Path, help="append the results here (JSON lines)")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    questions = read_questions(args.questions)
    options = {"num_thread": args.num_thread} if args.num_thread else {}
    asyncio.run(vectors(args.url, questions[:1], options))  # load the model before timing
    result: dict = {"label": args.label, "options": options, "runs": []}
    for clients in (int(n) for n in args.clients.split(",")):
        result["runs"].append(asyncio.run(run(args.url, questions, clients, args.seconds, options)))
        print(json.dumps(result["runs"][-1]), flush=True)
    check = asyncio.run(vectors(args.url, questions[:args.check], options))
    if args.save:
        args.save.write_text(json.dumps(check), encoding="utf-8")
    if args.reference:
        result["largest_difference_from_reference"] = largest_difference(
            check, json.loads(args.reference.read_text(encoding="utf-8")))
        print("largest difference from the reference:", result["largest_difference_from_reference"])
    if args.out:
        with args.out.open("a", encoding="utf-8") as out:
            out.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
