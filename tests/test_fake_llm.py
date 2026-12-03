"""The load test's fake LLM server (loadtest/fake_llm.py) answers the app's own LLM client (llm.py) as the BUas server
does: a plain reply, a streamed one, and counts of what it was asked."""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import uvicorn

from fake_llm import ANSWER_WORD, SHORT_REPLY, Waits, make_app
from ragapp import config, llm


@pytest.fixture
def fake_server(monkeypatch):
    """Starts the fake on a free local port with short waits; points llm.py at it. Yields its address."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    waits = Waits(short_s=0.2, first_token_s=0, answer_s=0, answer_tokens=5)
    server = uvicorn.Server(uvicorn.Config(make_app(waits), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(config, "LLM_BACKEND", "buas")
    monkeypatch.setattr(config, "BUAS_LLM_BASE_URL", f"{url}/v1")
    monkeypatch.setattr(config, "BUAS_LLM_API_KEY", "fake-key")
    yield url
    server.should_exit = True
    thread.join()


def test_plain_and_streamed_replies_through_the_apps_client(fake_server):
    assert llm.chat([{"role": "user", "content": "expand this"}]) == SHORT_REPLY
    pieces = []
    text = llm.chat([{"role": "user", "content": "answer this"}], on_token=pieces.append)
    assert pieces == [ANSWER_WORD] * 5
    assert text == (ANSWER_WORD * 5).strip()


def test_counts_calls_and_the_most_at_the_same_time(fake_server):
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda _: llm.chat([{"role": "user", "content": "q"}]), range(3)))
    assert httpx.get(f"{fake_server}/stats").json() == {"calls": 3, "max_in_flight": 3}
    httpx.delete(f"{fake_server}/stats")
    assert httpx.get(f"{fake_server}/stats").json() == {"calls": 0, "max_in_flight": 0}
