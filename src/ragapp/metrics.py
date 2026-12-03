"""Metrics at GET /metrics, in Prometheus' text format: a Prometheus server reads ("scrapes") them every few seconds
and keeps the history, for charts and alerts (e.g. "more than 5% of questions refused in the last 10 minutes").

The logs (logs.py) say what happened to each request; metrics are the running totals, cheap to keep and to query.
- ragapp_requests_total{method, route, status} and ragapp_request_seconds{route}: every request
- ragapp_refusals_total{status, reason}: 401 (invite_code), 429 (question_limit, answers_at_once) and 503 (busy,
  llm_down, deadline, service_down: embeddings or Qdrant, redis_down); a streamed answer's error event counts as its 503
- ragapp_answers_total{streamed, outcome}: done, failed, cancelled, unavailable
- ragapp_answer_seconds{step}: the time of each step of a finished answer (rewrite, retrieve, generate) and in total

Every label has a small fixed set of values (route: the API's own route templates, anything else "other"), so a
scanner trying random paths cannot make the number of series grow. No user content, address or id.
The counts are per API process; Prometheus scrapes each process and tells them apart (its `instance` label).
"""

from prometheus_client import Counter, Histogram

# Answers take seconds, not milliseconds: the default buckets (5 ms to 10 s) would put most of them in the last one
ANSWER_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 60, 90, 120)

REQUESTS = Counter("ragapp_requests", "HTTP requests, by route template and status", ["method", "route", "status"])
REQUEST_SECONDS = Histogram("ragapp_request_seconds", "Time until the last byte of the response", ["route"],
                            buckets=ANSWER_BUCKETS)
REFUSALS = Counter("ragapp_refusals", "Requests refused with 429 or 503, by reason", ["status", "reason"])
ANSWERS = Counter("ragapp_answers", "Answers, by how they ended", ["streamed", "outcome"])
ANSWER_SECONDS = Histogram("ragapp_answer_seconds", "Seconds of each step of a finished answer", ["step"],
                           buckets=ANSWER_BUCKETS)


def request(scope: dict, status: int, seconds: float) -> None:
    """Count a finished request. The route is the template the router matched (scope["route"], set by Starlette),
    so the label never holds a path a client made up."""
    route = getattr(scope.get("route"), "path", None) or "other"
    REQUESTS.labels(scope["method"], route, str(status)).inc()
    REQUEST_SECONDS.labels(route).observe(seconds)


def refusal(status: int, reason: str) -> None:
    REFUSALS.labels(str(status), reason).inc()


def answer(streamed: bool, outcome: str, timing_s: dict[str, float] | None) -> None:
    ANSWERS.labels(str(streamed).lower(), outcome).inc()
    for step, seconds in (timing_s or {}).items():
        ANSWER_SECONDS.labels(step).observe(seconds)
    if timing_s:
        ANSWER_SECONDS.labels("total").observe(sum(timing_s.values()))
