"""Load test 2: does the app itself grow with more API copies, once the LLM allows more answers at once?

The stack runs as a compose project of its own (loadtest/compose.yml): the fake LLM, and LLM_CALLS_PER_DAY = 19,500,
so 32 answer slots (capacity.py), next to any running stack. For each number of copies (--copies) this scales the API
to that many, waits until each copy answers, asks one question per copy (so each has its models loaded), and runs the
students of students.py at each --users level, aimed at the copies themselves (each has its own port), not through
the proxy and its per-address limits. Before each level the question limits are emptied (the test asks more than a
day's budget) and the fake's counts start again. Per level, next to students.py's summary:
- the most LLM calls the fake answered at once (the answer slots cap that);
- each copy's finished answers and the mean seconds of each step (rewrite, retrieve, generate), from its /metrics;
- each container's mean CPU while the level ran (docker stats, sampled; 100% = one CPU core).

    uv run python loadtest/scaling.py --env-file lt.env --codes codes.txt --questions questions.jsonl \
        --copies 1,2,4 --users 8,16,32,48 --seconds 60 --out evals/results/loadtest2_summary.json
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import httpx

from ragapp import capacity
from students import ask, level, numbered, read_questions

PROJECT = os.getenv("COMPOSE_PROJECT_NAME", "ragapp-loadtest")  # loadtest/compose.yml's name, unless set (compose reads it too)
FILES = ["-f", "docker-compose.yml", "-f", "loadtest/compose.yml"]
STEP = re.compile(r'^ragapp_answer_seconds_(sum|count)\{step="(\w+)"\} (\S+)$', re.MULTILINE)
DONE = re.compile(r'^ragapp_answers_total\{outcome="done",streamed="true"\} (\S+)$', re.MULTILINE)
BUDGET = re.compile(r'^ragapp_server_questions_per_day (\S+)$', re.MULTILINE)


def compose(env_file: Path, *args: str) -> str:
    command = ["docker", "compose", *FILES, "--env-file", str(env_file), *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def copy_urls(env_file: Path, copies: int) -> list[str]:
    """Each API copy's own address on this computer (loadtest/compose.yml publishes one port per copy)."""
    ports = [compose(env_file, "port", "--index", str(i), "api", "8000").strip() for i in range(1, copies + 1)]
    return [f"http://{port}" for port in ports]


def wait_live(urls: list[str], seconds: float = 180) -> None:
    until = time.monotonic() + seconds
    for url in urls:
        while True:
            try:
                if httpx.get(f"{url}/health/live", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > until:
                raise TimeoutError(f"{url} did not start")
            time.sleep(1)


def reset_limits(env_file: Path) -> None:
    """Empty the question limits' windows (ragapp:limit:*), so each level starts with the whole day's budget."""
    compose(env_file, "exec", "-T", "redis", "sh", "-c",
            "redis-cli --scan --pattern 'ragapp:limit:*' | xargs -r redis-cli del > /dev/null")


def step_totals(metrics: str) -> dict[str, list[float]]:
    """{step: [sum of seconds, count]} of finished answers, from one copy's /metrics text."""
    totals: dict[str, list[float]] = {}
    for kind, step, value in STEP.findall(metrics):
        totals.setdefault(step, [0.0, 0.0])[0 if kind == "sum" else 1] = float(value)
    return totals


def done_answers(metrics: str) -> int:
    match = DONE.search(metrics)
    return int(float(match.group(1))) if match else 0


def mean_steps(before: list[str], after: list[str]) -> dict[str, float]:
    """The mean seconds of each step over the answers finished between two reads of every copy's /metrics."""
    sums: dict[str, list[float]] = {}
    for old, new in zip(before, after):
        old_totals, new_totals = step_totals(old), step_totals(new)
        for step, (total, count) in new_totals.items():
            old_total, old_count = old_totals.get(step, [0.0, 0.0])
            added = sums.setdefault(step, [0.0, 0.0])
            added[0] += total - old_total
            added[1] += count - old_count
    return {step: round(total / count, 2) for step, (total, count) in sorted(sums.items()) if count}


def service(container: str) -> str:
    """ragapp-loadtest-api-3 -> api-3, ragapp-loadtest-ollama-2 -> ollama-2 (each copy on its own);
    ragapp-loadtest-qdrant-1 -> qdrant."""
    name = container.removeprefix(f"{PROJECT}-")
    base, _, number = name.rpartition("-")
    return name if base in ("api", "ollama") else base


def env_value(env_file: Path, name: str, default: str) -> str:
    """A NAME=value line of the env file, else the default (as compose reads it: loadtest/compose.yml)."""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            return value.strip()
    return default


class CpuSampler:
    """`docker stats` of the project's containers, again and again in a thread, until stop(): {service: mean CPU %}."""

    def __init__(self):
        self.samples: dict[str, list[float]] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "CpuSampler":
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.CPUPerc}}"],
                                 capture_output=True, text=True).stdout
            add_samples(self.samples, out)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        self._thread.join()
        return {name: round(sum(values) / len(values)) for name, values in sorted(self.samples.items())}


def add_samples(samples: dict[str, list[float]], stats: str) -> None:
    """One `docker stats` table ("name 12.34%" lines) into samples; containers of other projects are left out."""
    for line in stats.splitlines():
        name, _, cpu = line.partition(" ")
        if name.startswith(f"{PROJECT}-") and cpu.endswith("%"):
            samples.setdefault(service(name), []).append(float(cpu.rstrip("%")))


def metrics(urls: list[str]) -> list[str]:
    return [httpx.get(f"{url}/metrics", timeout=10).text for url in urls]


def run_level(urls, codes, questions, users, seconds, fake, env_file) -> dict:
    reset_limits(env_file)
    httpx.delete(f"{fake}/stats")
    before = metrics(urls)
    cpu = CpuSampler().start()
    summary = asyncio.run(level(urls, codes, questions, users, seconds))
    summary["cpu_percent"] = cpu.stop()
    after = metrics(urls)
    summary["llm_calls_at_once_max"] = httpx.get(f"{fake}/stats").json()["max_in_flight"]
    summary["answers_per_copy"] = [done_answers(new) - done_answers(old) for old, new in zip(before, after)]
    summary["step_s"] = mean_steps(before, after)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", type=Path, required=True,
                        help="QDRANT_API_KEY, REDIS_PASSWORD (throwaway values) and MODELS_DIR for the test project")
    parser.add_argument("--codes", type=Path, required=True, help="invite codes of the test project, one per line")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--fake", default="http://127.0.0.1:28099", help="the fake LLM (loadtest/compose.yml)")
    parser.add_argument("--copies", default="1,2,4")
    parser.add_argument("--users", default="8,16,32,48")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    codes = args.codes.read_text(encoding="utf-8").split()
    levels = [int(n) for n in args.users.split(",")]
    if max(levels) > len(codes):
        parser.error(f"{max(levels)} students need {max(levels)} codes; the file has {len(codes)}")
    questions = numbered(read_questions(args.questions))  # every question new: no expansion from the cache
    runs, limits = [], {}
    for copies in (int(n) for n in args.copies.split(",")):
        compose(args.env_file, "up", "-d", "--no-build", "--scale", f"api={copies}", "api")
        urls = copy_urls(args.env_file, copies)
        wait_live(urls)

        async def warm_up():
            async with httpx.AsyncClient(timeout=120) as client:
                for url in urls:
                    print(f"warm-up {url}: {(await ask(client, url, codes[0], next(questions))).outcome}", flush=True)

        asyncio.run(warm_up())
        budget = int(float(BUDGET.search(metrics(urls[:1])[0]).group(1)))
        embedding = int(env_value(args.env_file, "EMBED_QUESTIONS_PER_MINUTE", "400"))
        limits = {"server_questions_per_day": budget, "embed_questions_per_minute": embedding,
                  "embedders": int(env_value(args.env_file, "EMBEDDERS", "2")),
                  "embed_threads": int(env_value(args.env_file, "EMBED_THREADS", "4")),
                  "answer_slots": capacity.slots(capacity.answer_slots(budget), embedding)}
        for users in levels:
            summary = {"copies": copies} | run_level(urls, codes, questions, users, args.seconds, args.fake,
                                                     args.env_file)
            print(json.dumps(summary), flush=True)
            runs.append(summary)
            if args.out:  # after every level: a run stopped halfway keeps what it measured
                result = {"seconds_per_level": args.seconds, **limits, "levels": runs}
                args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
