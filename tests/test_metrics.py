"""GET /metrics: requests, refusals and answer timings in Prometheus' text format (pipeline faked, as in test_api)."""

import asyncio
import re
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import ragapp.api as api
from ragapp import config
from ragapp.answer_slots import AnswerSlots
from ragapp.limits import QuestionLimits

TODAY = "2026-11-26"


@pytest.fixture
def client(monkeypatch, api_redis):
    monkeypatch.setattr(config, "TEST_OVERRIDES", True)
    monkeypatch.setattr(api, "answer", lambda question, k, student, history=(), on_event=None: {
        "standalone_question": question, "answer": "Friday [1]", "sources": [], "trace_id": None,
        "timing_s": {"rewrite": 0.4, "retrieve": 1.1, "generate": 2.5}})
    client = TestClient(api.app, cookies={api.COOKIE: api._invites.create(1)[0]})
    client.put("/profile", json={"year": "Year2"}, params={"today": TODAY})
    return client


def value(name: str, **labels) -> float:
    """The metric's current value (0 before it was first counted): counters only grow, so tests compare."""
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_metrics_are_served_in_prometheus_text_format(client):
    response = client.get("/metrics", follow_redirects=False)  # at /metrics itself: no redirect to /metrics/
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/plain")
    for name in ("ragapp_requests_total", "ragapp_refusals_total", "ragapp_answers_total", "ragapp_answer_seconds"):
        assert f"# TYPE {name.removesuffix('_total')}" in response.text


def test_requests_are_counted_by_route_template_and_made_up_paths_as_other(client):
    """A scanner trying random paths must not make a new series for each one."""
    ok = value("ragapp_requests_total", method="GET", route="/health/live", status="200")
    other = value("ragapp_requests_total", method="GET", route="other", status="404")
    client.get("/health/live")
    client.get("/wp-admin/x1")
    client.get("/wp-admin/x2")
    assert value("ragapp_requests_total", method="GET", route="/health/live", status="200") == ok + 1
    assert value("ragapp_requests_total", method="GET", route="other", status="404") == other + 2
    assert "wp-admin" not in client.get("/metrics").text


def test_answers_and_their_step_times_are_counted(client):
    done = value("ragapp_answers_total", streamed="false", outcome="done")
    generated = value("ragapp_answer_seconds_count", step="generate")
    total = value("ragapp_answer_seconds_sum", step="total")
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    assert value("ragapp_answers_total", streamed="false", outcome="done") == done + 1
    assert value("ragapp_answer_seconds_count", step="generate") == generated + 1
    assert value("ragapp_answer_seconds_sum", step="total") == pytest.approx(total + 4.0)


def test_refusals_are_counted_by_reason(client, monkeypatch, api_redis):
    busy = value("ragapp_refusals_total", status="503", reason="busy")
    down = value("ragapp_refusals_total", status="503", reason="llm_down")
    limited = value("ragapp_refusals_total", status="429", reason="question_limit")
    no_code = value("ragapp_refusals_total", status="401", reason="invite_code")

    slots = AnswerSlots(api_redis, 1, 60, per_student=1)
    monkeypatch.setattr(api, "_answer_slots", slots)
    slot = slots.take("another student")  # one answer in progress
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 503
    slots.give_back(slot)

    monkeypatch.setattr(api.llm, "breaker", api.llm.Breaker(1, 30))
    api.llm.breaker.failure()
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 503
    monkeypatch.setattr(api.llm, "breaker", api.llm.Breaker(1, 30))

    monkeypatch.setattr(api, "_limits", QuestionLimits(api_redis, 0, 99, 100))
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 429

    assert TestClient(api.app).post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 401

    assert value("ragapp_refusals_total", status="503", reason="busy") == busy + 1
    assert value("ragapp_refusals_total", status="503", reason="llm_down") == down + 1
    assert value("ragapp_refusals_total", status="429", reason="question_limit") == limited + 1
    assert value("ragapp_refusals_total", status="401", reason="invite_code") == no_code + 1


# ---------------------------------------------------------------- read at each scrape (metrics.State), for the alerts


def test_the_day_s_budget_used_is_read_from_redis_at_each_scrape(client):
    """The count is the server's, shared by every copy (limits.py), so any copy reports the same number."""
    before = value("ragapp_server_questions_counted")
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    client.get("/metrics")
    assert value("ragapp_server_questions_counted") == before + 1
    assert value("ragapp_redis_up") == 1
    assert value("ragapp_server_questions_per_day") == config.SERVER_QUESTIONS_PER_DAY


def test_redis_down_is_reported_as_0_without_a_made_up_count(client, monkeypatch):
    """/metrics still answers (a failed scrape would look like the copy itself was down), with no budget value at
    all: a 0 there would look like a day with nothing used."""
    def down():
        raise ConnectionError("Redis did not answer")

    monkeypatch.setattr(api._limits, "server_questions", down)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert value("ragapp_redis_up") == 0
    assert REGISTRY.get_sample_value("ragapp_server_questions_counted") is None


def test_a_scrape_waiting_for_redis_holds_up_no_other_request_of_the_copy(monkeypatch, api_redis):
    """A scrape reads the day's count from Redis, which blocks until Redis answers or its timeouts (and redis-py's
    retries) run out. Meanwhile the copy's other requests, every stream among them, go on: here /health/live answers
    while the scrape still waits. On the event loop, the scrape would hold everything up until Redis answered."""
    redis_answers = threading.Event()  # Redis answers once /health/live did, or after 5 s at the latest

    def slow_redis():
        redis_answers.wait(5)
        return 0

    monkeypatch.setattr(api._limits, "server_questions", slow_redis)

    async def scrape_then_live():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://api") as client:
            start = time.monotonic()
            scrape = asyncio.create_task(client.get("/metrics"))
            await asyncio.sleep(0.2)  # the scrape is waiting for Redis now
            live = await client.get("/health/live")
            live_after = time.monotonic() - start
            redis_answers.set()
            return live.status_code, live_after, (await scrape).status_code

    live, live_after, scrape = asyncio.run(scrape_then_live())
    assert (live, scrape) == (200, 200)
    assert live_after < 2  # not the 5 s that Redis took


def test_every_way_an_answer_ends_is_counted_from_0_before_the_first():
    """A count that appears only at its first answer hides that answer from Prometheus' increase(), so the
    AnswersFailing alert would miss the first failed one. Every outcome the API logs is in metrics.ANSWER_OUTCOMES."""
    from pathlib import Path

    from ragapp import metrics

    api_py = Path(api.__file__).read_text(encoding="utf-8")
    logged = set(re.findall(r'_log_answer\((?:True|False), "(\w+)"', api_py))
    assert logged and logged <= set(metrics.ANSWER_OUTCOMES), logged - set(metrics.ANSWER_OUTCOMES)
    for streamed in ("true", "false"):
        for outcome in metrics.ANSWER_OUTCOMES:
            assert REGISTRY.get_sample_value("ragapp_answers_total", {"streamed": streamed, "outcome": outcome}) \
                is not None, (streamed, outcome)


def test_an_open_breaker_is_reported_as_llm_down(client):
    assert value("ragapp_llm_down") == 0
    for _ in range(config.LLM_DOWN_AFTER_FAILURES):
        api.llm.breaker.failure()
    assert value("ragapp_llm_down") == 1


def test_the_calendar_s_days_left_are_reported(client, monkeypatch):
    from datetime import date

    from ragapp import clock

    monkeypatch.setattr(clock, "today", lambda: date(2027, 8, 19))
    assert value("ragapp_calendar_days_left") == 10  # calendar.yaml's last day: 2027-08-29


def test_registering_the_state_reads_nothing():
    """REGISTRY.register() asks describe() for the names: it must not reach Redis while the API module imports."""
    from prometheus_client import CollectorRegistry

    from ragapp.metrics import State

    def never():
        raise AssertionError("read at registration")

    CollectorRegistry().register(State(never, 300, never, never))
