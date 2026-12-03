"""GET /metrics: requests, refusals and answer timings in Prometheus' text format (pipeline faked, as in test_api)."""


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
