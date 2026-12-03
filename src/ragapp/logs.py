"""Logs: one JSON line per request and per answer, for a log collector to count and chart.

Request: method, path, status, milliseconds (until the last byte, so a streamed answer counts in full).
Answer:  streamed or not, how it ended (done / cancelled / failed), the time of each step, the trace id.
No user content: no question, answer, network address or user id (the same default as tracing, TRACE_CONTENT=0).
uvicorn's own access log is switched off in the Dockerfile: it writes the client's address and the query string.
"""

import json
import logging
import time
from datetime import datetime, timezone

from ragapp import metrics

log = logging.getLogger("ragapp.api")


class JsonFormatter(logging.Formatter):
    """A record -> one line of JSON: time, level, logger, and the record's `fields` (or its message)."""

    def format(self, record: logging.LogRecord) -> str:
        line = {"time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
                "level": record.levelname, "logger": record.name}
        line |= getattr(record, "fields", None) or {"message": record.getMessage()}
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)  # the traceback, inside the one line
        return json.dumps(line, ensure_ascii=False)


def setup() -> None:
    """Send the app's logs (the "ragapp" loggers) to stderr as JSON lines, at INFO. Once per process."""
    logger = logging.getLogger("ragapp")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)


def write(**fields) -> None:
    log.info(fields.get("event", ""), extra={"fields": fields})


class RequestLog:
    """ASGI middleware: one "request" line when the response has ended, and its count and time in the metrics. A plain ASGI wrapper around `send` (as
    Starlette's own middleware is written), so it does not stand between a streamed answer and its client."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started, status = time.perf_counter(), 500  # 500 if the app fails before it answers

        async def send_and_note(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_note)
        finally:
            seconds = time.perf_counter() - started
            write(event="request", method=scope["method"], path=scope["path"], status=status, ms=round(seconds * 1000))
            metrics.request(scope, status, seconds)  # the router has put the matched route in the same scope
