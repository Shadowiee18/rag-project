"""/health's checks, with the services faked: no Qdrant, Ollama or LLM server needed."""

import threading
import time
from datetime import date

import fakeredis
import httpx
import pytest
import redis

import ragapp.health as health
from ragapp import config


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


def qdrant_with(monkeypatch, counts: dict[str, int]):
    """An in-memory Qdrant with these collections and point counts, as the app's three names."""
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    for name, count in counts.items():
        client.create_collection(name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
        if count:
            client.upsert(name, [models.PointStruct(id=i, vector=[1.0, 0.0]) for i in range(count)])
    monkeypatch.setattr(config, "COLLECTION", "c")
    monkeypatch.setattr(config, "BM25_COLLECTION", "c_bm25")
    monkeypatch.setattr(config, "COLBERT_COLLECTION", "c_colbert")
    monkeypatch.setattr(health, "get_client", lambda: client)


def test_qdrant_is_fine_when_the_three_collections_hold_as_many_chunks(monkeypatch):
    qdrant_with(monkeypatch, {"c": 3, "c_bm25": 3, "c_colbert": 3})
    assert health.check_qdrant() == ""


def test_qdrant_reports_missing_collections(monkeypatch):
    qdrant_with(monkeypatch, {"c": 3})
    assert health.check_qdrant() == "collections missing: c_bm25, c_colbert"


def test_qdrant_reports_collections_that_hold_different_numbers_of_chunks(monkeypatch):
    """A reranker collection missing chunks would silently sink those chunks to the bottom of every answer."""
    qdrant_with(monkeypatch, {"c": 3, "c_bm25": 3, "c_colbert": 2})
    assert health.check_qdrant() == "collections differ: c 3, c_bm25 3, c_colbert 2 chunks"


def test_redis_is_checked_with_a_ping(monkeypatch):
    monkeypatch.setattr(health.shared_state, "connect", lambda url: fakeredis.FakeRedis())
    assert health._run(health.check_redis) == {"ok": True}


def test_a_redis_that_does_not_answer_fails_the_check_without_its_address(monkeypatch):
    class Down:
        def ping(self):
            raise redis.ConnectionError("Error 10061 connecting to 10.0.0.5:6379")

    monkeypatch.setattr(health.shared_state, "connect", lambda url: Down())
    assert health._run(health.check_redis) == {"ok": False, "error": "ConnectionError"}
