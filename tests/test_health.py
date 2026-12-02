"""/health's checks, with the services faked: no Qdrant, Ollama or LLM server needed."""

import httpx
import pytest

import ragapp.health as health
from ragapp import config


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(health, "_cache", {"at": float("-inf"), "result": None})


def fake_checks(monkeypatch, **checks):
    monkeypatch.setattr(health, "CHECKS", checks)


def test_all_fine_is_ok(monkeypatch):
    fake_checks(monkeypatch, qdrant=lambda: "", ollama=lambda: "")
    assert health.health() == {"status": "ok", "checks": {"qdrant": {"ok": True}, "ollama": {"ok": True}}}


def test_a_problem_or_an_exception_makes_it_unavailable(monkeypatch):
    def refused():
        raise httpx.ConnectError("connection refused to http://10.0.0.1:6333")

    fake_checks(monkeypatch, qdrant=refused, ollama=lambda: "models not installed: x")
    result = health.health()
    assert result["status"] == "unavailable"
    assert result["checks"]["qdrant"] == {"ok": False, "error": "ConnectError"}  # no internal address
    assert result["checks"]["ollama"] == {"ok": False, "error": "models not installed: x"}


def test_http_errors_report_their_status(monkeypatch):
    def forbidden():
        request = httpx.Request("GET", "http://server/models")
        raise httpx.HTTPStatusError("403", request=request, response=httpx.Response(403, request=request))

    fake_checks(monkeypatch, llm_server=forbidden)
    assert health.health()["checks"]["llm_server"]["error"] == "HTTPStatusError (HTTP 403)"


def test_results_are_cached(monkeypatch):
    calls = []
    fake_checks(monkeypatch, qdrant=lambda: calls.append(1) or "")
    health.health()
    health.health()
    assert len(calls) == 1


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


def test_parallel_requests_run_the_checks_once_when_the_cache_runs_out(monkeypatch):
    import threading
    import time

    calls = []

    def slow_check():
        calls.append(1)
        time.sleep(0.2)
        return ""

    fake_checks(monkeypatch, qdrant=slow_check)
    threads = [threading.Thread(target=health.health) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
