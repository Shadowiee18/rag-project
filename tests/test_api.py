"""The HTTP API, with the RAG pipeline faked (no Ollama, no Qdrant) and its Redis state in fakeredis (api_redis)."""

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import redis
from anyio import to_thread
from fastapi import Request
from fastapi.testclient import TestClient

import ragapp.api as api
from ragapp import config, rewrite
from ragapp.answer_slots import AnswerSlots, Slot
from ragapp.expansion_cache import ExpansionCache
from ragapp.limits import QuestionLimits
from ragapp.profile_store import ProfileStore

TODAY = "2026-11-26"  # Year 2: Block B, week 3


@pytest.fixture(autouse=True)
def overrides_and_slots(monkeypatch, api_redis):
    """Most tests pin the date with `today` (a test override), and each test gets its own answer slots, limits and
    profiles (api_redis, conftest.py)."""
    monkeypatch.setattr(config, "TEST_OVERRIDES", True)


@pytest.fixture
def store():
    return api.app.dependency_overrides[api.get_store]()


def new_code() -> str:
    return api._invites.create(1)[0]


def student(**kwargs) -> TestClient:
    """A browser that has entered its own invite code: it has the cookie POST /invite-code sets."""
    return TestClient(api.app, cookies={api.COOKIE: new_code()}, **kwargs)  # keeps cookies, like a browser


@pytest.fixture
def client(store):
    return student()


@pytest.fixture
def seen(monkeypatch):
    """What the fake pipeline was called with; empty when it was not called."""
    calls = {}

    def fake_answer(question, k, student, history=(), on_event=None):
        calls.update(question=question, k=k, student=student, history=history)
        if on_event:
            on_event("sources", {"standalone_question": question, "sources": []})
            on_event("token", "Fri")
            on_event("token", "day [1]")
        if question == "crash":
            raise RuntimeError("server down at http://10.0.0.1")
        # As the real pipeline's result: with the texts behind the answer, which clients must not get
        return {"question": question, "standalone_question": question, "answer": "Friday [1]",
                "chunks": [{"text": "full chunk text"}], "context": [{"text": "full passage text"}],
                "search_query": "the search query", "calendar": ["a calendar fact"],
                "sources": [{"number": 1, "doc_id": "Year2/BlockB", "title": "Block B", "source": "https://x/b",
                             "score": 0.5}],
                "timing_s": {"generate": 1.0}, "trace_id": None}

    monkeypatch.setattr(api, "answer", fake_answer)
    return calls


def save_year(client, year="Year2", today=TODAY):
    return client.put("/profile", json={"year": year}, params={"today": today})


def test_the_search_models_load_when_the_api_starts_not_on_the_first_question(monkeypatch):
    """The keyword (BM25) and reranker (ColBERT) models load before the API takes requests, so no question waits for
    them, two first questions can't load them twice, and missing model files stop the start at once.
    `with TestClient` runs the app's startup; the plain TestClient of the other tests does not."""
    loaded = []
    monkeypatch.setattr(api, "load_bm25", lambda: loaded.append("bm25"))
    monkeypatch.setattr(api, "load_colbert", lambda: loaded.append("colbert"))
    with TestClient(api.app):
        assert loaded == ["bm25", "colbert"]


def test_the_expansion_cache_is_on_while_the_api_runs(monkeypatch, api_redis):
    """Repeated questions reuse their expansion from Redis while the API runs; after it stops, the pipeline asks the
    LLM every time again (as evals, which run without Redis, always do)."""
    monkeypatch.setattr(api, "load_bm25", lambda: None)
    monkeypatch.setattr(api, "load_colbert", lambda: None)
    monkeypatch.setattr(api, "_redis", api_redis)
    with TestClient(api.app):
        assert isinstance(rewrite.cache, ExpansionCache) and rewrite.cache.client is api_redis
        assert (rewrite.cache.model, rewrite.cache.prompt) == (config.LLM_MODEL, rewrite.EXPAND_PROMPT)
    assert rewrite.cache is None


def test_health_ok_and_unavailable(client, monkeypatch):
    monkeypatch.setattr(api, "check_health", lambda: {"status": "ok", "checks": {"qdrant": {"ok": True}}})
    assert client.get("/health").status_code == 200
    down = {"status": "unavailable", "checks": {"qdrant": {"ok": False, "error": "ConnectError"}}}
    monkeypatch.setattr(api, "check_health", lambda: down)
    response = client.get("/health")
    assert response.status_code == 503 and response.json() == down


def test_health_says_checking_until_the_first_check_is_done(client, monkeypatch):
    monkeypatch.setattr(api, "check_health", lambda: None)
    response = client.get("/health")
    assert response.status_code == 503 and response.json() == {"status": "checking"}
    assert response.headers["retry-after"] == "5"


def test_liveness_asks_no_service(client, monkeypatch):
    """Docker restarts a container whose check fails: a down LLM server must not restart a healthy API process."""
    monkeypatch.setattr(api, "check_health", lambda: pytest.fail("the liveness check ran the full check"))
    response = client.get("/health/live")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


# ---------------------------------------------------------------- /profile


# ---------------------------------------------------------------- invite codes (invites.py)


def test_entering_a_valid_code_sets_a_private_cookie(store):
    browser = TestClient(api.app)
    response = browser.post("/invite-code", json={"code": new_code().upper()})  # as typed
    assert response.status_code == 204
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and f"max-age={400 * 24 * 3600}" in cookie
    assert browser.get("/profile", params={"today": TODAY}).status_code == 200


@pytest.mark.parametrize("code", ["", "not a code", "0000-0000-0000-0000-0000-0000"])
def test_a_code_that_was_not_made_gets_401_and_no_cookie(store, code):
    response = TestClient(api.app).post("/invite-code", json={"code": code})
    assert response.status_code == 401 and response.headers["www-authenticate"] == "InviteCode"
    assert response.json()["detail"] == "That invite code is not valid. Check it and try again."
    assert "set-cookie" not in response.headers


def no_code():
    return TestClient(api.app)


def made_up_code():
    return TestClient(api.app, cookies={api.COOKIE: "0000-0000-0000-0000-0000-0000"})


def revoked_code():
    browser = student()
    api._invites.revoke(browser.cookies[api.COOKIE])
    return browser


@pytest.mark.parametrize("browser", [no_code, made_up_code, revoked_code])
@pytest.mark.parametrize("method, path, body", [
    ("GET", "/profile", None), ("PUT", "/profile", {"year": "Year2"}), ("DELETE", "/profile", None),
    ("POST", "/ask", {"q": "vpn", "year": "Year2"}), ("POST", "/ask/stream", {"q": "vpn", "year": "Year2"}),
])
def test_without_a_valid_code_nothing_about_a_student_is_answered(store, seen, browser, method, path, body):
    """The question budget is spent only on codes this server made: no address or made-up id counts instead."""
    response = browser().request(method, path, json=body, params={"today": TODAY})
    assert response.status_code == 401 and response.headers["www-authenticate"] == "InviteCode"
    assert response.json()["detail"] == "Enter your invite code to use the study assistant."
    assert seen == {}


def test_the_extension_sends_its_code_as_a_header(store, seen):
    extension = TestClient(api.app, headers={api.CODE_HEADER: new_code()})  # it gets no cookie
    assert extension.post("/ask", json={"q": "vpn", "year": "Year2", "today": TODAY}).status_code == 200


def test_the_extension_sends_the_code_where_the_api_reads_it():
    """The extension is not run by these tests: check that it names the API's header and routes."""
    panel = (Path(api.__file__).parents[2] / "extension" / "panel.js").read_text(encoding="utf-8")
    assert f'"{api.CODE_HEADER}": settings.code' in panel and "/invite-code" in panel
    assert "/client-id" not in panel  # the route is gone


def test_signing_out_clears_the_cookie_so_the_next_person_is_asked_for_a_code(store, seen):
    """On a shared PC the cookie is the login: signing out must remove it (page script cannot: it is HttpOnly)."""
    client = TestClient(api.app)  # signs in as the chat page does, so the browser holds the cookie the server set
    assert client.post("/invite-code", json={"code": new_code()}).status_code == 204
    save_year(client)
    response = client.post("/sign-out")
    assert response.status_code == 204
    cookie = response.headers["set-cookie"].lower()
    assert cookie.startswith(f'{api.COOKIE}=""') and "max-age=0" in cookie
    assert "httponly" in cookie and "samesite=lax" in cookie and "path=/" in cookie  # as it was set: same cookie
    assert api.COOKIE not in client.cookies
    assert client.get("/profile", params={"today": TODAY}).status_code == 401
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 401 and seen == {}


@pytest.mark.parametrize("browser", [no_code, made_up_code, revoked_code])
def test_signing_out_works_without_a_valid_code(store, browser):
    """Nothing to check first: clearing the cookie is always allowed, also for a code that was revoked meanwhile."""
    assert browser().post("/sign-out").status_code == 204


def test_signing_out_keeps_the_code_valid_and_the_saved_year(client, store):
    """Sign-out ends this device's session only: the student can sign in again with the same code, on any device."""
    save_year(client)
    code = client.cookies[api.COOKIE]
    client.post("/sign-out")
    again = TestClient(api.app)
    assert again.post("/invite-code", json={"code": code}).status_code == 204
    assert again.get("/profile", params={"today": TODAY}).json()["ask_year"] is False


def test_the_sign_out_cookie_is_secure_over_https(store):
    """Over https the cookie was set Secure; the one that replaces it is Secure too."""
    proxy = TestClient(api.app, base_url="https://testserver")
    assert "secure" in proxy.post("/sign-out").headers["set-cookie"].lower()


def test_the_chat_page_and_the_extension_can_sign_out():
    """Neither is run by these tests: check that each has a sign-out control wired to what clears the code."""
    page = Path(api.__file__).with_name("chat.html").read_text(encoding="utf-8")
    assert 'id="sign-out"' in page and 'fetch("/sign-out", { method: "POST" })' in page
    assert '$("sign-out").addEventListener("click", signOut)' in page
    extension = Path(api.__file__).parents[2] / "extension"
    assert 'id="sign-out"' in (extension / "panel.html").read_text(encoding="utf-8")
    panel = (extension / "panel.js").read_text(encoding="utf-8")
    assert '$("sign-out").addEventListener("click", signOut)' in panel and 'saveSettings({ code: "" })' in panel


def test_a_revoked_code_stops_working_at_once(client, seen):
    save_year(client)
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    api._invites.revoke(client.cookies[api.COOKIE])
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 401


# ---------------------------------------------------------------- /profile


def test_a_new_student_is_asked_the_year(client):
    assert client.get("/profile", params={"today": TODAY}).json()["ask_year"] is True


def test_saving_the_year_returns_where_the_student_is(client):
    response = save_year(client)
    assert response.status_code == 200
    assert response.json()["label"] == "Year 2 · Block B · week 3"


def test_the_saved_year_is_remembered(client):
    save_year(client)
    profile = client.get("/profile", params={"today": TODAY}).json()
    assert (profile["ask_year"], profile["year"], profile["block"], profile["week"]) == (False, "Year2", "BlockB", 3)


def test_a_new_academic_year_asks_again(client):
    save_year(client)
    profile = client.get("/profile", params={"today": "2027-09-15"}).json()
    assert (profile["ask_year"], profile["academic_year"], profile["year"]) == (True, "2027-28", "Year2")


def test_answering_again_in_the_new_year_replaces_the_saved_year(client, store):
    save_year(client)
    save_year(client, "Year3", "2027-09-15")
    assert store.get(api._invites.user(client.cookies[api.COOKIE])).year == "Year3"


def test_the_same_code_on_another_device_is_the_same_student(client):
    """Typed again (another browser, the extension), a code brings back its saved year."""
    save_year(client, "Year3")
    other = TestClient(api.app, headers={api.CODE_HEADER: client.cookies[api.COOKIE]})
    assert other.get("/profile", params={"today": TODAY}).json()["year"] == "Year3"


def test_two_students_have_their_own_profiles(store):
    one, two = student(), student()
    save_year(one, "Year1")
    save_year(two, "Year3")
    assert one.get("/profile", params={"today": TODAY}).json()["year"] == "Year1"
    assert two.get("/profile", params={"today": TODAY}).json()["year"] == "Year3"


def test_a_student_can_delete_the_saved_year(client, store):
    """"Forget me": the profile is gone from Redis, so the year is asked again. The code stays: the student still has
    it. (The question limits' counters are not deleted: they expire within a day, and deleting them would hand out
    their questions again.)"""
    save_year(client)
    response = client.delete("/profile")
    assert response.status_code == 204
    assert store.get(api._invites.user(client.cookies[api.COOKIE])) is None
    assert client.get("/profile", params={"today": TODAY}).json()["ask_year"] is True


def test_the_cookie_is_secure_over_https_only(store):
    """Over https (behind the proxy: its X-Forwarded-Proto, trusted from its address only) the browser sends the cookie
    over https only. Over plain http, on this computer only, a Secure cookie would not be sent back at all."""
    def cookie(base_url):
        return TestClient(api.app, base_url=base_url).post("/invite-code", json={"code": new_code()}).headers["set-cookie"]

    assert "Secure" in cookie("https://testserver") and "Secure" not in cookie("http://testserver")


def test_deleting_without_a_profile_changes_nothing(client, store):
    assert client.delete("/profile").status_code == 204


def test_saving_rejects_an_unknown_year(client):
    assert client.put("/profile", json={"year": "Year4"}).status_code == 422


# ---------------------------------------------------------------- /ask


def test_ask_uses_the_saved_year_and_the_block_of_today(client, seen):
    save_year(client)
    response = client.post("/ask", json={"q": "whats due", "today": TODAY})

    assert response.status_code == 200
    assert response.json()["answer"] == "Friday [1]"
    assert response.json()["student"]["label"] == "Year 2 · Block B · week 3"
    assert (seen["student"].year, seen["student"].block, seen["student"].today) == ("Year2", "BlockB", date(2026, 11, 26))


def test_ask_sends_the_answer_and_its_sources_but_no_course_text(client, seen):
    """The passages the model read are full text from login-protected course pages: they stay on the server.
    Clients get what the stream sends too: the question searched, the answer, the sources (title + link), timings."""
    save_year(client)
    response = client.post("/ask", json={"q": "whats due", "today": TODAY})
    assert set(response.json()) == {"standalone_question", "answer", "sources", "timing_s", "trace_id", "student"}
    assert response.json()["sources"][0]["title"] == "Block B"
    for hidden in ("full chunk text", "full passage text", "the search query", "a calendar fact"):
        assert hidden not in response.text


def test_ask_without_a_profile_asks_for_the_year_first(client, seen):
    response = client.post("/ask", json={"q": "vpn", "today": TODAY})
    assert response.status_code == 409
    assert seen == {}  # the pipeline did not run


def test_ask_with_a_profile_from_last_academic_year_asks_again(client, seen):
    save_year(client)
    assert client.post("/ask", json={"q": "vpn", "today": "2027-09-15"}).status_code == 409
    assert seen == {}


def test_ask_in_the_summer_says_the_block_is_unknown(client, seen):
    save_year(client, today="2027-07-20")
    response = client.post("/ask", json={"q": "whats due", "today": "2027-07-20"})
    assert response.json()["student"]["label"] == "Year 2 · block unknown (summer holiday)"
    assert seen["student"].block == ""


def test_year_and_block_override_the_profile_for_testing(client, seen):
    response = client.post("/ask", json={"q": "whats due", "year": "Year1", "block": "BlockC", "today": TODAY})
    assert response.status_code == 200
    assert (seen["student"].year, seen["student"].block) == ("Year1", "BlockC")


def test_a_year_override_alone_takes_the_block_from_the_date(client, seen):
    client.post("/ask", json={"q": "whats due", "year": "Year3", "today": TODAY})
    assert seen["student"].block == "Semester1"


def test_ask_rejects_an_unknown_block(client):
    assert client.post("/ask", json={"q": "vpn", "year": "Year2", "block": "BlockZ"}).status_code == 422


def test_questions_are_only_sent_with_post(client, seen):
    """One way in for a question (POST /ask, POST /ask/stream), so every rule is applied in one place."""
    assert client.get("/ask", params={"q": "vpn", "year": "Year2"}).status_code == 405
    assert seen == {}


# ---------------------------------------------------------------- the chat page


def test_the_chat_page_is_served_at_the_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/profile" in response.text and "/ask" in response.text
    assert 'fetch("/invite-code"' in response.text and 'id="code-form"' in response.text  # it asks for the code


def test_the_chat_page_may_run_only_its_own_script_and_style(client):
    """Content-Security-Policy: the browser runs only the script and style written in the page (by their SHA-256),
    the page talks only to this server, and no other site can frame it. An injected <script> would not run."""
    import base64
    import hashlib
    import re

    # a browser reads a line end as "\n" whatever the file has (HTML's input stream preprocessing)
    page = Path(api.__file__).with_name("chat.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    policy = client.get("/").headers["content-security-policy"]
    for tag in ("script", "style"):
        blocks = re.findall(rf"<{tag}>(.*?)</{tag}>", page, re.S)
        assert blocks
        for block in blocks:
            digest = base64.b64encode(hashlib.sha256(block.encode()).digest()).decode()
            assert f"'sha256-{digest}'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy
    for rule in ("default-src 'none'", "connect-src 'self'", "frame-ancestors 'none'", "base-uri 'none'"):
        assert rule in policy


def test_every_response_carries_the_security_headers(client, monkeypatch):
    monkeypatch.setattr(api, "check_health", lambda: {"status": "ok", "checks": {}})
    for response in (client.get("/"), client.get("/health"), client.post("/invite-code", json={"code": ""}),
                     client.get("/missing"),
                     client.post("/ask", json={})):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert response.headers["x-frame-options"] == "DENY" and response.headers["cache-control"] == "no-store"
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert client.get("/health").headers["content-security-policy"].startswith("default-src 'none'")


def test_the_api_docs_are_off_unless_a_setting_turns_them_on(client):
    """/docs, /redoc and /openapi.json describe every route and field to anyone: on only with API_DOCS=1."""
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


# ---------------------------------------------------------------- POST /ask (follow-up questions)


def test_post_ask_passes_the_earlier_turns_on(client, seen):
    save_year(client)
    history = [{"question": "what is the report about?", "answer": "It is about data quality [1]."}]
    response = client.post("/ask", json={"q": "and when is it due?", "history": history, "today": TODAY})
    assert response.status_code == 200
    assert seen["question"] == "and when is it due?"
    assert seen["history"] == history
    assert seen["student"].year == "Year2"
    assert "chunks" not in response.json()


def test_post_ask_without_history_is_a_single_question(client, seen):
    save_year(client)
    assert client.post("/ask", json={"q": "when is the deadline?", "today": TODAY}).status_code == 200
    assert seen["history"] == []


def test_post_ask_asks_the_year_first(client, seen):
    assert client.post("/ask", json={"q": "when is it due?", "today": TODAY}).status_code == 409
    assert seen == {}


def test_post_ask_rejects_an_oversized_history(client, seen):
    save_year(client)
    history = [{"question": "q", "answer": "a"}] * 21
    assert client.post("/ask", json={"q": "and?", "history": history, "today": TODAY}).status_code == 422


def test_a_body_over_the_size_cap_is_refused_before_it_is_read(client, seen):
    """A body is held in memory and parsed before its fields are checked: past MAX_REQUEST_BYTES, 413 at once."""
    save_year(client)
    too_big = '{"q": "' + "x" * config.MAX_REQUEST_BYTES + '"}'
    response = client.post("/ask", content=too_big, headers={"Content-Type": "application/json"})
    assert response.status_code == 413 and seen == {}
    # without a Content-Length (sent in pieces) the bytes are counted as they arrive
    pieces = (too_big[i:i + 65536].encode() for i in range(0, len(too_big), 65536))
    assert client.post("/ask", content=pieces, headers={"Content-Type": "application/json"}).status_code == 413


def test_the_largest_valid_question_fits_under_the_size_cap(client, seen):
    save_year(client)
    history = [{"question": "q" * 2000, "answer": "a" * 8000}] * 20  # the most AskIn accepts
    assert client.post("/ask", json={"q": "x" * 2000, "history": history, "today": TODAY}).status_code == 200


def test_a_client_cannot_ask_for_more_passages_than_the_evaluated_setting(client, seen):
    """Each passage brings its neighbour chunks: more than TOP_K of them can overflow the local model's window."""
    save_year(client)
    for path in ("/ask", "/ask/stream"):
        assert client.post(path, json={"q": "vpn", "k": config.TOP_K + 1, "today": TODAY}).status_code == 422
    assert seen == {}
    assert client.post("/ask", json={"q": "vpn", "k": config.TOP_K, "today": TODAY}).status_code == 200


# ---------------------------------------------------------------- POST /ask/stream


def stream_events(response):
    import json

    return [json.loads(line) for line in response.text.splitlines() if line]


def test_stream_sends_sources_then_tokens_then_done(client, seen):
    save_year(client)
    history = [{"question": "what is the report?", "answer": "A data quality report [1]."}]
    response = client.post("/ask/stream", json={"q": "and when is it due?", "history": history, "today": TODAY})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = stream_events(response)
    assert [e["type"] for e in events] == ["sources", "token", "token", "done"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Friday [1]"
    assert events[-1]["answer"] == "Friday [1]" and events[-1]["student"]["year"] == "Year2"
    assert seen["history"] == history


def test_stream_reads_the_saved_profile_off_the_event_loop(client, store, seen, monkeypatch):
    """The profile read is a blocking Redis call: on the event loop it would stall every other request of the
    process, so the async stream endpoint runs it in a worker thread."""
    save_year(client)
    on_loop = []

    def get(user_id):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:  # no event loop in this thread: a worker thread
            on_loop.append(False)
        return ProfileStore.get(store, user_id)

    monkeypatch.setattr(store, "get", get)
    assert client.post("/ask/stream", json={"q": "when?", "today": TODAY}).status_code == 200
    assert on_loop == [False]


def test_stream_asks_the_year_first(client, seen):
    assert client.post("/ask/stream", json={"q": "when?", "today": TODAY}).status_code == 409
    assert seen == {}


def test_stream_failure_ends_with_an_error_event_without_details(client, seen):
    save_year(client)
    events = stream_events(client.post("/ask/stream", json={"q": "crash", "today": TODAY}))
    assert events[-1] == {"type": "error", "message": "The answer could not be finished."}


def test_the_stream_ends_even_when_the_slot_cannot_be_given_back(client, seen, monkeypatch, caplog):
    """Redis fails at the very end: the answer was sent, so the stream must still end (the slot runs out on its
    own), not leave the client waiting for nginx's timeout."""
    class Slots:
        def take(self, user):
            return "slot"

        def give_back(self, token):
            raise redis.ConnectionError("Error 10061 connecting to redis:6379")

    monkeypatch.setattr(api, "_answer_slots", Slots())
    save_year(client)
    finished = []
    reader = threading.Thread(target=lambda: finished.append(
        stream_events(client.post("/ask/stream", json={"q": "when?", "today": TODAY}))), daemon=True)
    reader.start()
    reader.join(timeout=10)
    assert finished and finished[0][-1]["type"] == "done"
    assert "answer slot not given back" in caplog.text


def test_ask_rejects_an_overlong_question(client, seen):
    save_year(client)
    assert client.post("/ask", json={"q": "x" * 2001, "today": TODAY}).status_code == 422
    assert seen == {}


# ---------------------------------------------------------------- test overrides, busy limit, client leaving


def test_without_test_overrides_today_and_block_are_refused_but_year_is_not(client, seen, monkeypatch):
    monkeypatch.setattr(config, "TEST_OVERRIDES", False)
    assert client.get("/profile", params={"today": TODAY}).status_code == 403
    assert client.post("/ask", json={"q": "vpn", "year": "Year2", "today": TODAY}).status_code == 403
    assert client.post("/ask", json={"q": "vpn", "year": "Year2", "block": "BlockC"}).status_code == 403
    assert seen == {}
    # the student's own year is fine (the extension sends it); the date is the server's
    assert client.post("/ask", json={"q": "vpn", "year": "Year2"}).status_code == 200
    assert seen["student"].today == api.clock.today()


def test_the_server_date_is_the_dutch_one_not_the_containers_utc(client, seen, monkeypatch):
    """At 00:30 on Monday in Breda a container's UTC clock still says Sunday 23:30: the student is in the new week."""

    class SundayNightUTC(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 29, 23, 30, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(api.clock, "datetime", SundayNightUTC)
    save_year(client)
    profile = client.get("/profile").json()  # no `today`: the server's own date
    assert (profile["block"], profile["week"]) == ("BlockB", 4)  # Monday 30 November; Sunday was week 3
    client.post("/ask", json={"q": "what is due this week"})
    assert seen["student"].today == date(2026, 11, 30)


def test_busy_server_answers_503_at_once_and_frees_its_slot_afterwards(client, seen, monkeypatch, api_redis):
    slots = AnswerSlots(api_redis, 1, 60, per_student=1)
    monkeypatch.setattr(api, "_answer_slots", slots)
    save_year(client)
    slot = slots.take("another student")  # one answer already in progress
    for response in (client.post("/ask", json={"q": "vpn", "today": TODAY}),
                     client.post("/ask/stream", json={"q": "vpn", "today": TODAY})):
        assert response.status_code == 503 and response.headers["retry-after"] == "5"
    slots.give_back(slot)
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    assert client.post("/ask/stream", json={"q": "crash", "today": TODAY}).status_code == 200  # fails inside
    assert isinstance(slots.take("another student"), Slot)  # every slot came back, also after the failed answer


def test_one_code_cannot_take_every_answer_slot(client, seen, monkeypatch, api_redis):
    """Four slots, one answer at a time per code: a second answer from the same code is refused (429, it is about
    this student, not the server) and counted nowhere, and another student is still answered."""
    one_per_minute(monkeypatch, api_redis)
    slots = AnswerSlots(api_redis, 4, 60, per_student=1)
    monkeypatch.setattr(api, "_answer_slots", slots)
    save_year(client)
    mine = slots.take(api._invites.user(client.cookies[api.COOKIE]))  # this student's first answer is in progress
    for path in ("/ask", "/ask/stream"):
        response = client.post(path, json={"q": "vpn", "today": TODAY})
        assert response.status_code == 429 and response.headers["retry-after"] == "5"
        assert response.json()["detail"] == ("The limit is 1 question at a time. You can ask your next question "
                                             "when the answer to your last one is finished.")
    assert seen == {}
    other = student()
    save_year(other)
    assert other.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    slots.give_back(mine)
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200  # the minute's one question


# ---------------------------------------------------------------- threads: never fewer than the answer slots


def test_a_streamed_answer_has_a_thread_for_every_answer_slot():
    """One copy may hold every slot (they are shared by all copies), so it has a thread for each."""
    assert api.ANSWER_THREADS._max_workers == config.MAX_CONCURRENT_ANSWERS


def test_as_many_streamed_answers_run_at_once_as_there_are_slots(store, monkeypatch, api_redis):
    """40 slots, more than asyncio's default executor ever has (min(32, CPUs + 4)): all 40 streamed answers in one
    copy run at the same time. Each waits until all 40 are running; with fewer threads, the rest would never start
    while the first ones hold their slots, and every answer would end with an error."""
    many = 40
    monkeypatch.setattr(api, "_answer_slots", AnswerSlots(api_redis, many, 60, per_student=1))
    monkeypatch.setattr(api, "ANSWER_THREADS", ThreadPoolExecutor(max_workers=many))
    all_running = threading.Barrier(many, timeout=10)

    def fake_answer(question, k, student, history=(), on_event=None):
        all_running.wait()
        return {"answer": "done", "timing_s": {}, "trace_id": None}

    monkeypatch.setattr(api, "answer", fake_answer)

    async def one_student(code: str) -> str:
        request = Request({"type": "http", "headers": [(b"x-invite-code", code.encode())], "client": ("1.2.3.4", 1)})
        response = await api.ask_stream(api.AskIn(q="when?", year="Year2"), request, store)
        return [line async for line in response.body_iterator][-1]

    async def everyone():
        return await asyncio.gather(*(one_student(new_code()) for _ in range(many)))

    last_lines = asyncio.run(everyone())
    assert all('"type": "done"' in line for line in last_lines)


def test_sync_answers_and_short_requests_have_their_own_threads(monkeypatch, api_redis):
    """AnyIO's pool runs sync POST /ask for its whole answer, and the short Redis reads of every other request: one
    thread per slot, and AnyIO's own default of 40 on top, so a copy busy with every slot still answers the rest."""
    monkeypatch.setattr(api, "load_bm25", lambda: None)
    monkeypatch.setattr(api, "load_colbert", lambda: None)
    monkeypatch.setattr(api, "_redis", api_redis)
    with TestClient(api.app) as running:
        threads = running.portal.call(lambda: to_thread.current_default_thread_limiter().total_tokens)
    assert threads == config.MAX_CONCURRENT_ANSWERS + config.OTHER_THREADS == config.MAX_CONCURRENT_ANSWERS + 40


def test_a_client_that_leaves_stops_the_answer_at_its_next_piece(store, monkeypatch, caplog, api_redis):
    caplog.set_level(logging.INFO, logger="ragapp")
    steps = []
    gate = threading.Event()

    def fake_answer(question, k, student, history=(), on_event=None):
        on_event("sources", {"standalone_question": question, "sources": []})
        gate.wait(5)  # the client leaves meanwhile
        try:
            on_event("token", "more text")
        except api._Cancelled:
            steps.append("stopped")
            raise
        steps.append("kept going")
        return {}

    monkeypatch.setattr(api, "answer", fake_answer)
    slots = AnswerSlots(api_redis, 1, 60, per_student=1)
    monkeypatch.setattr(api, "_answer_slots", slots)

    async def leave_after_the_first_line():
        code = new_code().encode()  # the extension's: no cookie, the code in a header
        request = Request({"type": "http", "headers": [(b"x-invite-code", code)], "client": ("1.2.3.4", 5000)})
        response = await api.ask_stream(api.AskIn(q="when is it due?", year="Year2"), request, store)
        lines = response.body_iterator
        assert '"sources"' in await lines.__anext__()
        await lines.aclose()  # the client disconnects
        gate.set()

    asyncio.run(leave_after_the_first_line())
    for _ in range(50):  # the pipeline runs in a worker thread
        if steps:
            break
        time.sleep(0.05)
    assert steps == ["stopped"]
    for _ in range(50):
        if isinstance(slots.take("another student"), Slot):
            break
        time.sleep(0.05)
    else:
        pytest.fail("the answer slot was not given back")
    answers = [r.fields for r in caplog.records if getattr(r, "fields", {}).get("event") == "answer"]
    assert answers == [{"event": "answer", "streamed": True, "outcome": "cancelled", "trace_id": None}]


# ---------------------------------------------------------------- question limits (limits.py)

def one_per_minute(monkeypatch, api_redis):
    monkeypatch.setattr(api, "_limits", QuestionLimits(api_redis, 1, 99, 100))


def test_asking_too_quickly_gets_429_saying_when_and_no_answer(client, seen, monkeypatch, api_redis):
    one_per_minute(monkeypatch, api_redis)
    save_year(client)
    assert client.post("/ask", json={"q": "first", "today": TODAY}).status_code == 200
    seen.clear()
    for response in (client.post("/ask", json={"q": "second", "today": TODAY}),
                     client.post("/ask/stream", json={"q": "second", "today": TODAY})):  # refused before streaming
        assert response.status_code == 429 and response.headers["retry-after"] == "60"
        assert "in 60 seconds" in response.json()["detail"]
    assert seen == {}


def test_each_browser_and_each_extension_has_its_own_limit(store, seen, monkeypatch, api_redis):
    one_per_minute(monkeypatch, api_redis)
    first, second = student(), student()
    for browser in (first, second):
        save_year(browser)
        assert browser.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    assert first.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 429

    body = {"q": "vpn", "year": "Year2", "today": TODAY}  # the extension: no cookie, its code in a header
    extension_a, extension_b = ({api.CODE_HEADER: new_code()} for _ in range(2))
    assert TestClient(api.app).post("/ask", json=body, headers=extension_a).status_code == 200
    assert TestClient(api.app).post("/ask", json=body, headers=extension_b).status_code == 200
    assert TestClient(api.app).post("/ask", json=body, headers=extension_a).status_code == 429


def test_one_code_on_two_devices_shares_one_limit(client, seen, monkeypatch, api_redis):
    """Sharing a code shares one student's questions: it never makes more of them."""
    one_per_minute(monkeypatch, api_redis)
    save_year(client)
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    extension = TestClient(api.app, headers={api.CODE_HEADER: client.cookies[api.COOKIE]})
    assert extension.post("/ask", json={"q": "vpn", "year": "Year2", "today": TODAY}).status_code == 429


@pytest.mark.parametrize("trusted, secure", [("testclient", True), ("127.0.0.1", False)])
def test_only_a_trusted_proxy_can_say_the_request_came_over_https(store, trusted, secure):
    """uvicorn reads X-Forwarded-Proto only from the addresses in FORWARDED_ALLOW_IPS (infra/README.md, "Behind a
    reverse proxy"): from the proxy, https makes the cookie Secure; from anyone else, the header is ignored."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    proxy = TestClient(ProxyHeadersMiddleware(api.app, trusted_hosts=trusted))  # TestClient connects as "testclient"
    response = proxy.post("/invite-code", json={"code": new_code()}, headers={"X-Forwarded-Proto": "https"})
    assert ("Secure" in response.headers["set-cookie"]) is secure


def test_students_behind_one_campus_address_each_have_their_own_limits(store, seen, monkeypatch, api_redis):
    """No limit counts the network address: a whole campus behind one address does not share one limit."""
    one_per_minute(monkeypatch, api_redis)
    body = {"q": "vpn", "year": "Year2", "today": TODAY}
    for _ in range(5):  # all from the TestClient's one address
        assert TestClient(api.app, headers={api.CODE_HEADER: new_code()}).post("/ask", json=body).status_code == 200


def test_a_refused_question_gives_its_answer_slot_back(client, seen, monkeypatch, api_redis):
    one_per_minute(monkeypatch, api_redis)
    slots = AnswerSlots(api_redis, 1, 60, per_student=1)
    monkeypatch.setattr(api, "_answer_slots", slots)
    save_year(client)
    client.post("/ask", json={"q": "vpn", "today": TODAY})
    assert client.post("/ask/stream", json={"q": "vpn", "today": TODAY}).status_code == 429
    assert isinstance(slots.take("another student"), Slot)


def test_a_busy_server_does_not_count_the_question(client, seen, monkeypatch, api_redis):
    """503 means "try again in a few seconds": the retry must not find the minute's question used up."""
    one_per_minute(monkeypatch, api_redis)
    slots = AnswerSlots(api_redis, 1, 60, per_student=1)
    monkeypatch.setattr(api, "_answer_slots", slots)
    save_year(client)
    slot = slots.take("another student")
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 503
    slots.give_back(slot)
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200


def test_while_the_llm_server_is_down_questions_get_503_at_once_and_are_not_counted(client, seen, monkeypatch, api_redis):
    """No slot taken, no pipeline run, no question used up: the student is told when to try again."""
    one_per_minute(monkeypatch, api_redis)
    now = [0.0]
    monkeypatch.setattr(api.llm, "breaker", api.llm.Breaker(1, 120, clock=lambda: now[0]))
    save_year(client)
    api.llm.breaker.failure()  # the server is down for 120 s
    for response in (client.post("/ask", json={"q": "vpn", "today": TODAY}),
                     client.post("/ask/stream", json={"q": "vpn", "today": TODAY})):
        assert response.status_code == 503 and response.headers["retry-after"] == "120"
        assert "Try again in 2 minutes" in response.json()["detail"]
    assert seen == {}
    now[0] += 121
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200  # the minute's one question


def test_each_answer_runs_within_one_deadline_and_past_it_gets_503(client, monkeypatch):
    deadlines = []

    def slow_answer(question, k, student, history=(), on_event=None):
        deadlines.append(api.llm._deadline.get())  # set for this question's LLM calls
        raise api.llm.LLMUnavailable("the question's deadline passed")

    monkeypatch.setattr(api, "answer", slow_answer)
    save_year(client)
    response = client.post("/ask", json={"q": "vpn", "today": TODAY})
    assert response.status_code == 503 and response.headers["retry-after"] == "5"
    events = stream_events(client.post("/ask/stream", json={"q": "vpn", "today": TODAY}))
    assert events[-1]["type"] == "error" and "unavailable" in events[-1]["message"]
    assert len(deadlines) == 2 and all(d is not None for d in deadlines)
    assert api.llm._deadline.get() is None  # only around the answer, not left behind


def wrapped_connection_error() -> Exception:
    """An error a client library raised while handling a refused connection (as Qdrant's client does)."""
    try:
        try:
            raise ConnectionRefusedError(111, "Connection refused")
        except OSError:
            raise RuntimeError("the client library's own error")
    except RuntimeError as error:
        return error


@pytest.mark.parametrize("error", [
    api.llm.LLMUnavailable("LLM server: 503"),  # still failing after the retry
    ConnectionError("Failed to connect to Ollama"),  # the embedding model
    wrapped_connection_error(),  # Qdrant
], ids=["llm", "embeddings", "qdrant"])
def test_a_service_that_does_not_answer_gets_503_not_500(client, monkeypatch, error):
    def failing(question, k, student, history=(), on_event=None):
        raise error

    monkeypatch.setattr(api, "answer", failing)
    save_year(client)
    response = client.post("/ask", json={"q": "vpn", "today": TODAY})
    assert response.status_code == 503 and "Try again" in response.json()["detail"]
    assert int(response.headers["retry-after"]) >= 5
    events = stream_events(client.post("/ask/stream", json={"q": "vpn", "today": TODAY}))
    assert events[-1]["type"] == "error" and "unavailable" in events[-1]["message"]


@pytest.mark.parametrize("error", [
    api.llm.LLMUnavailable("the question's deadline passed", reason="deadline"),
    api.llm.LLMUnavailable("LLM server: 503"),  # still failing after the retry
    wrapped_connection_error(),  # Qdrant, mid-answer
], ids=["deadline", "llm", "qdrant"])
@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_a_503_after_the_question_was_counted_gives_it_back(store, monkeypatch, api_redis, error, path):
    """The 503 says "try again": that retry must not cost the student's minute or day, nor the server's day.
    One question a minute and a day per student, two a day for the server."""
    monkeypatch.setattr(api, "_limits", QuestionLimits(api_redis, 1, 1, 2))
    failing = [error]

    def fails_once(question, k, student, history=(), on_event=None):
        if failing:
            raise failing.pop()
        return {"answer": "Friday", "standalone_question": question, "sources": [], "timing_s": {}, "trace_id": None}

    monkeypatch.setattr(api, "answer", fails_once)
    first, second, third = (TestClient(api.app, headers={api.CODE_HEADER: new_code()}) for _ in range(3))
    body = {"q": "vpn", "year": "Year2", "today": TODAY}
    response = first.post(path, json=body)
    assert response.status_code == 503 if path == "/ask" else stream_events(response)[-1]["type"] == "error"
    assert first.post("/ask", json=body).status_code == 200  # the student's one question, at once
    assert second.post("/ask", json=body).status_code == 200  # the server's second question
    assert third.post("/ask", json=body).status_code == 429  # nothing was handed out twice


def test_a_question_that_ends_in_a_bug_or_a_client_leaving_stays_counted(client, seen, monkeypatch, api_redis):
    """Only a service being down gives the question back. A bug (500) or a student who stops the stream used the
    LLM server all the same: giving those back would let anyone ask without limit by leaving each answer early."""
    one_per_minute(monkeypatch, api_redis)
    save_year(client := student(raise_server_exceptions=False))
    assert client.post("/ask", json={"q": "crash", "today": TODAY}).status_code == 500
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 429


def test_a_finished_answer_is_sent_even_when_the_slot_cannot_be_given_back(client, seen, monkeypatch, caplog):
    """As the stream: the LLM server already answered, so a Redis failure at the very end must not turn the answer
    into a 503 (and the student's question was counted). The slot runs out on its own (answer_slots.py)."""
    class Slots:
        def take(self, user):
            return "slot"

        def give_back(self, token):
            raise redis.ConnectionError("Error 10061 connecting to redis:6379")

    monkeypatch.setattr(api, "_answer_slots", Slots())
    save_year(client)
    response = client.post("/ask", json={"q": "vpn", "today": TODAY})
    assert response.status_code == 200 and response.json()["answer"] == "Friday [1]"
    assert "answer slot not given back" in caplog.text


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_a_503_stays_a_503_when_the_question_cannot_be_given_back(client, monkeypatch, api_redis, caplog, path):
    """Redis fails while the question is given back: the student is still told the service is down and when to try
    again, not shown a Redis error."""
    class Limits:
        def take(self, user):
            return "counted"

        def give_back(self, counted):
            raise redis.ConnectionError("Error 10061 connecting to redis:6379")

    def down(question, k, student, history=(), on_event=None):
        raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setattr(api, "_limits", Limits())
    monkeypatch.setattr(api, "answer", down)
    save_year(client)
    response = client.post(path, json={"q": "vpn", "today": TODAY})
    if path == "/ask":
        assert response.status_code == 503 and response.headers["retry-after"] == "30"
    else:
        assert "unavailable" in stream_events(response)[-1]["message"]
    assert "question not given back" in caplog.text


def test_a_bug_in_the_pipeline_is_still_a_500(store, seen):
    save_year(client := student(raise_server_exceptions=False))
    assert client.post("/ask", json={"q": "crash", "today": TODAY}).status_code == 500


def test_a_year_from_the_extension_given_last_academic_year_asks_again(client, seen):
    """The extension keeps the year itself (no cookie), so it says which academic year the student gave it in."""
    body = {"q": "vpn", "year": "Year2", "today": TODAY}  # TODAY is in 2026-27
    assert client.post("/ask/stream", json=body | {"year_given_in": "2025-26"}).status_code == 409
    assert client.post("/ask/stream", json=body | {"year_given_in": "2026-27"}).status_code == 200
    assert client.post("/ask", json=body).status_code == 200  # older clients: the year counts as this year's
    assert client.post("/ask", json=body | {"year_given_in": "last year"}).status_code == 422


class RedisDown:
    """A limit or the invite codes, whose Redis (REDIS_URL) does not answer."""

    def take(self, *keys):
        raise redis.ConnectionError("Error 10061 connecting to redis:6379")

    user = take


def test_a_redis_that_is_down_answers_503_and_gives_the_slot_back(client, seen, monkeypatch, api_redis):
    save_year(client)
    slots = AnswerSlots(api_redis, 1, 60, per_student=1)
    monkeypatch.setattr(api, "_answer_slots", slots)
    monkeypatch.setattr(api, "_limits", RedisDown())
    for path in ("/ask", "/ask/stream"):
        response = client.post(path, json={"q": "vpn", "today": TODAY})
        assert response.status_code == 503 and response.headers["retry-after"] == "30"
        assert response.json()["detail"] == "Sorry, the study assistant is unavailable right now. Try again in 30 seconds."
    assert isinstance(slots.take("another student"), Slot)  # the slot came back both times
    monkeypatch.setattr(api, "_invites", RedisDown())
    assert client.get("/profile").status_code == 503
