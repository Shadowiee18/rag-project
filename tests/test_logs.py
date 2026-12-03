"""One JSON log line per request and per answer, without user content (no question, address or user id)."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

import ragapp.api as api
from ragapp.limits import QuestionLimits
from ragapp.logs import JsonFormatter

QUESTION = "when is the secret deadline?"


def extension() -> TestClient:
    """A client with its own invite code, sent as the extension sends it."""
    return TestClient(api.app, headers={api.CODE_HEADER: api._invites.create(1)[0]})


@pytest.fixture
def lines(caplog, store, seen):
    """The JSON fields of every ragapp log record, in order."""
    caplog.set_level(logging.INFO, logger="ragapp")
    return lambda: [record.fields for record in caplog.records if hasattr(record, "fields")]


@pytest.fixture
def store(api_redis):
    """The API's limits, slots and profiles on fakeredis (api_redis, conftest.py)."""


@pytest.fixture
def seen(monkeypatch, api_redis):
    def fake_answer(question, k, student, history=(), on_event=None):
        if on_event:
            on_event("token", "Friday")
        return {"standalone_question": question, "answer": "Friday", "chunks": [], "sources": [], "trace_id": None,
                "timing_s": {"rewrite": 0.1, "retrieve": 0.2, "generate": 0.3}}

    monkeypatch.setattr(api, "answer", fake_answer)


def test_an_answer_logs_the_request_and_the_answer_steps_but_not_the_question(lines, caplog):
    response = extension().post("/ask", json={"q": QUESTION, "year": "Year2"})
    assert response.status_code == 200
    answer, request = lines()
    assert answer == {"event": "answer", "streamed": False, "outcome": "done", "trace_id": None,
                      "timing_s": {"rewrite": 0.1, "retrieve": 0.2, "generate": 0.3}}
    assert request["event"] == "request" and request["method"] == "POST" and request["path"] == "/ask"
    assert request["status"] == 200 and request["ms"] >= 0
    assert "secret" not in caplog.text and "testclient" not in caplog.text  # no question, no address


def test_a_refused_question_is_logged_with_its_status(lines, monkeypatch, api_redis):
    monkeypatch.setattr(api, "_limits", QuestionLimits(api_redis, 1, 100, 100, 99, 100))
    client = extension()
    client.post("/ask", json={"q": "vpn", "year": "Year2"})
    client.post("/ask", json={"q": "vpn", "year": "Year2"})
    assert [line["status"] for line in lines() if line["event"] == "request"] == [200, 429]


def test_a_streamed_answer_logs_how_it_ended_and_the_request_lasts_until_the_stream_ends(lines):
    response = extension().post("/ask/stream", json={"q": QUESTION, "year": "Year2"})
    assert response.status_code == 200
    answer = next(line for line in lines() if line["event"] == "answer")
    assert answer["streamed"] is True and answer["outcome"] == "done"
    assert lines()[-1]["event"] == "request"  # written after the last piece of the stream, not at its start


def test_the_formatter_writes_one_json_object_per_line():
    record = logging.LogRecord("ragapp.api", logging.INFO, __file__, 1, "request", None, None)
    record.fields = {"event": "request", "status": 200}
    line = JsonFormatter().format(record)
    assert "\n" not in line
    assert json.loads(line) | {"time": "x"} == {"time": "x", "level": "INFO", "logger": "ragapp.api",
                                                "event": "request", "status": 200}
