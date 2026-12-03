"""A stand-in for the BUas LLM server, for the load test (loadtest/students.py): same API, no real model, no BUas
calls.

It speaks the part of the OpenAI chat API the app uses (llm.py): GET /v1/models, and POST /v1/chat/completions plain
(the query expansion and follow-up rewrite) or streamed (the answer). It only waits as long as the real server does
and sends a dummy reply, so a load test measures our own side (answer slots, embedding, search, rerank, two API
copies) with the LLM's time held fixed. What it cannot show: how the real server slows down when it is busy.

The waits are the slowest seen in real traces of qwen3.8-27b on the BUas server (Langfuse, 2026-11-27, 4 answers,
and the full-stack check of 2026-12-03, 1 answer): expansion 0.73-0.93 s, answer 1.2-4.4 s for 29-72 tokens.

GET /stats: the calls it got and the most it was answering at the same time (the app's MAX_CONCURRENT_ANSWERS should
cap that); DELETE /stats starts the counts again.

    uv run uvicorn fake_llm:app --app-dir loadtest --port 8099
"""

import asyncio
import json
import time
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse


@dataclass(frozen=True)
class Waits:
    short_s: float = 0.93  # a plain call (expansion, rewrite): the whole reply after this
    first_token_s: float = 0.6  # a streamed answer: its first piece after this
    answer_s: float = 4.37  # ... and its last piece this long after the request
    answer_tokens: int = 72


SHORT_REPLY = "course study question"  # what the expansion returns: a few search words
ANSWER_WORD = "word "


def make_app(waits: Waits = Waits()) -> FastAPI:
    app = FastAPI()
    stats = {"calls": 0, "in_flight": 0, "max_in_flight": 0}

    def start() -> None:
        stats["calls"] += 1
        stats["in_flight"] += 1
        stats["max_in_flight"] = max(stats["max_in_flight"], stats["in_flight"])

    def end() -> None:
        stats["in_flight"] -= 1

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": "fake", "object": "model"}]}

    @app.get("/stats")
    def get_stats():
        return {"calls": stats["calls"], "max_in_flight": stats["max_in_flight"]}

    @app.delete("/stats")
    def reset_stats():
        stats.update(calls=0, max_in_flight=stats["in_flight"])

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        body = await request.json()
        model, created = body.get("model", "fake"), int(time.time())
        start()
        if not body.get("stream"):
            try:
                await asyncio.sleep(waits.short_s)
            finally:
                end()
            return {"id": "fake", "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": SHORT_REPLY}}],
                    "usage": {"prompt_tokens": 210, "completion_tokens": 4, "total_tokens": 214}}

        def chunk(delta: dict, finish: str | None = None) -> str:
            data = {"id": "fake", "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(data)}\n\n"

        async def pieces():
            try:
                await asyncio.sleep(waits.first_token_s)
                yield chunk({"role": "assistant", "content": ANSWER_WORD})
                gap = (waits.answer_s - waits.first_token_s) / max(1, waits.answer_tokens - 1)
                for _ in range(waits.answer_tokens - 1):
                    await asyncio.sleep(gap)
                    yield chunk({"content": ANSWER_WORD})
                yield chunk({}, "stop")
                yield "data: [DONE]\n\n"
            finally:  # also when the client leaves mid-answer
                end()

        return StreamingResponse(pieces(), media_type="text/event-stream")

    return app


app = make_app()
