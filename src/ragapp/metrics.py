"""Metrics at GET /metrics, in Prometheus' text format: a Prometheus server reads ("scrapes") them every few seconds
and keeps the history, for charts and alerts (e.g. "more than 5% of questions refused in the last 10 minutes").

The logs (logs.py) say what happened to each request; metrics are the running totals, cheap to keep and to query.
- ragapp_requests_total{method, route, status} and ragapp_request_seconds{route}: every request
- ragapp_refusals_total{status, reason}: 401 (invite_code), 429 (question_limit, answers_at_once) and 503 (busy,
  llm_down, deadline, service_down: embeddings or Qdrant, redis_down); a streamed answer's error event counts as its 503
- ragapp_answers_total{streamed, outcome}: done, failed, cancelled, unavailable
- ragapp_answer_seconds{step}: the time of each step of a finished answer (rewrite, retrieve, generate) and in total
- read when Prometheus scrapes (State, below), for alerts that must fire even when nobody asks a question:
  ragapp_redis_up, ragapp_server_questions_counted / ragapp_server_questions_per_day (the day's budget),
  ragapp_llm_down (this copy's breaker) and ragapp_calendar_days_left

Every label has a small fixed set of values (route: the API's own route templates, anything else "other"), so a
scanner trying random paths cannot make the number of series grow. No user content, address or id.
The counts are per API process; Prometheus scrapes each process and tells them apart (its `instance` label).
"""

from collections.abc import Callable

from prometheus_client import Counter, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

# Answers take seconds, not milliseconds: the default buckets (5 ms to 10 s) would put most of them in the last one
ANSWER_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 60, 90, 120)

REQUESTS = Counter("ragapp_requests", "HTTP requests, by route template and status", ["method", "route", "status"])
REQUEST_SECONDS = Histogram("ragapp_request_seconds", "Time until the last byte of the response", ["route"],
                            buckets=ANSWER_BUCKETS)
REFUSALS = Counter("ragapp_refusals", "Requests refused with 429 or 503, by reason", ["status", "reason"])
ANSWERS = Counter("ragapp_answers", "Answers, by how they ended", ["streamed", "outcome"])
# Every outcome starts at 0. A series that only appears at its first count makes that first count invisible to
# Prometheus' increase(), which needs a value before it: an alert on failed answers would miss the first one.
ANSWER_OUTCOMES = ("done", "failed", "cancelled", "unavailable")
for _streamed in ("true", "false"):
    for _outcome in ANSWER_OUTCOMES:
        ANSWERS.labels(_streamed, _outcome)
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


class State(Collector):
    """Gauges read at each scrape (every 15 s per copy: one Redis GET), not counted as requests come in: Redis being
    down, the budget running out or the calendar ending are things to know before a student asks. Register once:
    REGISTRY.register(State(...)).
    - server_questions(): the questions counted in the server's daily window (limits.py); if it raises, Redis did not
      answer: ragapp_redis_up is 0 and the count is left out (Prometheus then has no value, rather than a false 0)
    - budget: the server's questions a day
    - llm_down(): whether this copy's breaker counts the LLM server as down (llm.py)
    - calendar_days_left(): days until calendar.yaml's last day (health.py)
    """

    HELP = {
        "ragapp_redis_up": "1 if Redis answered at this scrape, else 0",
        "ragapp_server_questions_counted": "Questions counted in the server's daily window open now (all copies)",
        "ragapp_server_questions_per_day": "The server's budget of questions a day (a third of LLM_CALLS_PER_DAY)",
        "ragapp_llm_down": "1 while this copy counts the LLM server as down (its breaker is open), else 0",
        "ragapp_calendar_days_left": "Days until the last day in calendar.yaml (negative after it)",
    }

    def __init__(self, server_questions: Callable[[], int], budget: int, llm_down: Callable[[], bool],
                 calendar_days_left: Callable[[], int]):
        self._server_questions, self._budget = server_questions, budget
        self._llm_down, self._calendar_days_left = llm_down, calendar_days_left

    def describe(self):
        """The names only, without reading anything: REGISTRY.register() calls this, not collect()."""
        return [GaugeMetricFamily(name, help_) for name, help_ in self.HELP.items()]

    def collect(self):
        try:
            counted, up = self._server_questions(), 1
        except Exception:  # any failure to read it: a timeout, a refused connection, a wrong password
            counted, up = None, 0
        values = {"ragapp_redis_up": up, "ragapp_server_questions_counted": counted,
                  "ragapp_server_questions_per_day": self._budget, "ragapp_llm_down": int(self._llm_down()),
                  "ragapp_calendar_days_left": self._calendar_days_left()}
        for name, value in values.items():
            if value is not None:
                yield GaugeMetricFamily(name, self.HELP[name], value=value)
