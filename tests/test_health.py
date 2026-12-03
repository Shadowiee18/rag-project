"""/health's checks, with the services faked: no Qdrant, Ollama or LLM server needed."""

import threading
import time
from datetime import date

import fakeredis
import httpx
import pytest
import redis

import ragapp.health as health
from ragapp import config, store


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(health, "_cache", {"at": float("-inf"), "result": None, "refreshing": False})


def fake_checks(monkeypatch, warnings=None, **checks):
    monkeypatch.setattr(health, "CHECKS", checks)
    monkeypatch.setattr(health, "WARNINGS", warnings or {})


def test_the_calendar_check_warns_before_calendar_yaml_runs_out():
    """calendar.yaml's last academic year ends on 29 August 2027."""
    assert health.check_calendar(date(2026, 12, 3)) == ""
    assert health.check_calendar(date(2027, 6, 30)) == ""  # 60 days left
    assert health.check_calendar(date(2027, 7, 1)) == ("calendar.yaml ends on 2027-08-29, in 59 days: add the next "
                                                       "academic year")
    assert health.check_calendar(date(2027, 8, 30)).startswith("calendar.yaml ended on 2027-08-29")


def test_a_warning_is_reported_but_the_status_stays_ok(monkeypatch):
    """Without the calendar, questions are still answered: a load balancer must not take the API out of service."""
    fake_checks(monkeypatch, qdrant=lambda: "", warnings={"calendar": lambda: "calendar.yaml ends on ..."})
    assert health.refresh() == {"status": "ok", "checks": {"qdrant": {"ok": True},
                                                           "calendar": {"ok": True, "warning": "calendar.yaml ends on ..."}}}
    fake_checks(monkeypatch, qdrant=lambda: "", warnings={"calendar": lambda: ""})
    assert health.refresh()["checks"]["calendar"] == {"ok": True}


def test_the_real_checks_include_the_calendar(monkeypatch):
    monkeypatch.setattr(health.clock, "today", lambda: date(2027, 8, 1))
    assert "in 28 days" in health.WARNINGS["calendar"]()


def test_all_fine_is_ok(monkeypatch):
    fake_checks(monkeypatch, qdrant=lambda: "", ollama=lambda: "")
    assert health.refresh() == {"status": "ok", "checks": {"qdrant": {"ok": True}, "ollama": {"ok": True}}}


def test_a_problem_or_an_exception_makes_it_unavailable(monkeypatch):
    def refused():
        raise httpx.ConnectError("connection refused to http://10.0.0.1:6333")

    fake_checks(monkeypatch, qdrant=refused, ollama=lambda: "models not installed: x")
    result = health.refresh()
    assert result["status"] == "unavailable"
    assert result["checks"]["qdrant"] == {"ok": False, "error": "ConnectError"}  # no internal address
    assert result["checks"]["ollama"] == {"ok": False, "error": "models not installed: x"}


def test_http_errors_report_their_status(monkeypatch):
    def forbidden():
        request = httpx.Request("GET", "http://server/models")
        raise httpx.HTTPStatusError("403", request=request, response=httpx.Response(403, request=request))

    fake_checks(monkeypatch, llm_server=forbidden)
    assert health.refresh()["checks"]["llm_server"]["error"] == "HTTPStatusError (HTTP 403)"


def wait_for_refresh():
    for thread in threading.enumerate():
        if thread.name == "health-refresh":
            thread.join(5)


def test_results_are_cached(monkeypatch):
    calls, release = [], threading.Event()
    fake_checks(monkeypatch, qdrant=lambda: calls.append(1) or release.wait(5) and "")
    assert health.health() is None  # nothing checked yet: the first check starts in the background
    release.set()
    wait_for_refresh()
    for _ in range(3):
        assert health.health()["status"] == "ok"
    assert len(calls) == 1


def test_a_burst_during_a_slow_refresh_gets_the_last_result_at_once_and_costs_one_check(monkeypatch):
    """While a service is down a check takes up to ~30 s. Requests meanwhile must not wait for it (each waiting
    request would hold a worker thread), and must not start checks of their own."""
    release = threading.Event()
    calls = []

    def slow_check():
        calls.append(1)
        release.wait(5)
        return "down"

    fake_checks(monkeypatch, qdrant=slow_check)
    old = {"status": "ok", "checks": {"qdrant": {"ok": True}}}
    monkeypatch.setattr(health, "_cache", {"at": time.monotonic() - health.CACHE_SECONDS - 1, "result": old,
                                           "refreshing": False})
    started = time.perf_counter()
    results = [health.health() for _ in range(50)]
    assert time.perf_counter() - started < 1  # nobody waited for the slow check
    assert all(r["status"] == "ok" and r["age_s"] >= health.CACHE_SECONDS for r in results)
    assert len(calls) == 1
    release.set()
    wait_for_refresh()
    fresh = health.health()
    assert fresh["status"] == "unavailable" and fresh["age_s"] == 0 and len(calls) == 1


def test_llm_server_must_serve_the_model(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "buas")
    monkeypatch.setattr(config, "LLM_MODEL", "big-model")
    monkeypatch.setattr(config, "BUAS_LLM_BASE_URL", "http://server/api")
    monkeypatch.setattr(config, "BUAS_LLM_API_KEY", "test-key")
    served = {"data": [{"id": "other-model"}]}
    monkeypatch.setattr(health.httpx, "get", lambda url, **kw: httpx.Response(200, json=served, request=httpx.Request("GET", url)))
    assert health.check_llm_server() == "model big-model not served"
    served["data"].append({"id": "big-model"})
    assert health.check_llm_server() == ""


def qdrant_with(monkeypatch, create=None):
    """An in-memory Qdrant as the app's Qdrant, with the collection `create(client)` makes under the app's name."""
    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:")
    if create:
        create(client)
    monkeypatch.setattr(config, "COLLECTION", "c")
    monkeypatch.setattr(health, "get_client", lambda: client)


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")  # a no-op in the in-memory mode
def test_qdrant_is_fine_when_the_collection_has_the_three_vectors(monkeypatch):
    qdrant_with(monkeypatch, lambda client: store.create_collection(client, "c", dense_size=2, colbert_size=2))
    assert health.check_qdrant() == ""


def test_qdrant_reports_a_missing_collection(monkeypatch):
    qdrant_with(monkeypatch)
    assert health.check_qdrant() == "collection missing: c"


def test_qdrant_reports_a_collection_built_before_the_three_vectors_shared_one(monkeypatch):
    """Such a version has only the meaning vectors: every search would fail. The reindex builds the new layout."""
    from qdrant_client import models

    qdrant_with(monkeypatch, lambda client: client.create_collection(
        "c", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)))
    assert health.check_qdrant() == "vectors missing: dense, bm25, colbert (rebuild the index: python -m ragapp.reindex)"


def test_redis_is_checked_with_a_ping_on_the_processs_one_client(monkeypatch):
    """The same client the API uses (its connection pool), not a new one every refresh."""
    made = []
    monkeypatch.setattr(health.shared_state, "connect", lambda url: made.append(url) or fakeredis.FakeRedis())
    health.shared_state.client.cache_clear()
    try:
        assert health._run(health.check_redis) == {"ok": True}
        assert health._run(health.check_redis) == {"ok": True}
    finally:
        health.shared_state.client.cache_clear()
    assert len(made) == 1


def test_a_redis_that_does_not_answer_fails_the_check_without_its_address(monkeypatch):
    class Down:
        def ping(self):
            raise redis.ConnectionError("Error 10061 connecting to 10.0.0.5:6379")

    monkeypatch.setattr(health.shared_state, "client", lambda: Down())
    assert health._run(health.check_redis) == {"ok": False, "error": "ConnectionError"}
