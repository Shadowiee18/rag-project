"""The HTTP API, with the RAG pipeline faked (no Ollama, no Qdrant) and its Redis state in fakeredis (api_redis)."""

import asyncio
import logging
import threading
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import redis
from fastapi import Request
from fastapi.testclient import TestClient

import ragapp.api as api
from ragapp import config
from ragapp.answer_slots import AnswerSlots
from ragapp.limits import MINUTE, QuestionLimits, RateLimit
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


@pytest.fixture
def client(store):
    return TestClient(api.app)  # keeps cookies between requests, like a browser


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


def test_a_new_visitor_is_asked_the_year_and_gets_no_cookie(client):
    response = client.get("/profile", params={"today": TODAY})
    assert response.json()["ask_year"] is True
    assert "set-cookie" not in response.headers  # an id is only handed out when there is something to save


def test_saving_the_year_sets_a_private_cookie_and_returns_where_the_student_is(client):
    response = save_year(client)
    assert response.status_code == 200
    assert response.json()["label"] == "Year 2 · Block B · week 3"
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie


def test_the_saved_year_is_remembered(client):
    save_year(client)
    profile = client.get("/profile", params={"today": TODAY}).json()
    assert (profile["ask_year"], profile["year"], profile["block"], profile["week"]) == (False, "Year2", "BlockB", 3)


def test_a_new_academic_year_asks_again(client):
    save_year(client)
    profile = client.get("/profile", params={"today": "2027-09-15"}).json()
    assert (profile["ask_year"], profile["academic_year"], profile["year"]) == (True, "2027-28", "Year2")


def test_answering_again_in_the_new_year_keeps_the_same_user(client, store):
    first = save_year(client).cookies[api.COOKIE]
    second = save_year(client, "Year3", "2027-09-15")
    assert api.COOKIE not in second.cookies or second.cookies[api.COOKIE] == first
    assert store.get(first).year == "Year3"


def test_two_browsers_have_their_own_profiles(store):
    one, two = TestClient(api.app), TestClient(api.app)
    save_year(one, "Year1")
    save_year(two, "Year3")
    assert one.get("/profile", params={"today": TODAY}).json()["year"] == "Year1"
    assert two.get("/profile", params={"today": TODAY}).json()["year"] == "Year3"


def test_a_malformed_cookie_counts_as_no_profile(client, store):
    store.save("x' OR '1'='1", "Year2", "2026-27")
    client.cookies.set(api.COOKIE, "x' OR '1'='1")
    assert client.get("/profile", params={"today": TODAY}).json()["ask_year"] is True


def test_a_student_can_delete_the_saved_profile_and_the_cookie(client, store):
    """"Forget me": the profile is gone from Redis and the browser drops the cookie, so the year is asked again.
    (The question limits' counters for that id are not deleted: they expire within a day, and deleting them would
    hand out their questions again.)"""
    user = save_year(client).cookies[api.COOKIE]
    response = client.delete("/profile")
    assert response.status_code == 204
    assert store.get(user) is None
    assert api.COOKIE in response.headers["set-cookie"] and "Max-Age=0" in response.headers["set-cookie"]
    assert api.COOKIE not in client.cookies
    assert client.get("/profile", params={"today": TODAY}).json()["ask_year"] is True


def test_the_cookie_is_secure_over_https_only(store):
    """Over https (behind the proxy: its X-Forwarded-Proto, trusted from its address only) the browser sends the cookie
    over https only. Over plain http, on this computer only, a Secure cookie would not be sent back at all."""
    secure = save_year(TestClient(api.app, base_url="https://testserver")).headers["set-cookie"]
    plain = save_year(TestClient(api.app)).headers["set-cookie"]
    assert "Secure" in secure and "Secure" not in plain


def test_deleting_without_a_profile_changes_nothing(client, store):
    store.save("someone", "Year2", "2026-27")
    assert client.delete("/profile").status_code == 204
    client.cookies.set(api.COOKIE, "someone")  # not signed by this server: names nobody
    assert client.delete("/profile").status_code == 204
    assert store.get("someone").year == "Year2"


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
    for response in (client.get("/"), client.get("/health"), client.post("/client-id"), client.get("/missing"),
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
        def take(self):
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
    slots = AnswerSlots(api_redis, 1, 60)
    monkeypatch.setattr(api, "_answer_slots", slots)
    save_year(client)
    slot = slots.take()  # one answer already in progress
    for response in (client.post("/ask", json={"q": "vpn", "today": TODAY}),
                     client.post("/ask/stream", json={"q": "vpn", "today": TODAY})):
        assert response.status_code == 503 and response.headers["retry-after"] == "5"
    slots.give_back(slot)
    assert client.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    assert client.post("/ask/stream", json={"q": "crash", "today": TODAY}).status_code == 200  # fails inside
    assert slots.take()  # every slot came back, also after the failed answer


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
    slots = AnswerSlots(api_redis, 1, 60)
    monkeypatch.setattr(api, "_answer_slots", slots)

    async def leave_after_the_first_line():
        request = Request({"type": "http", "headers": [], "client": ("1.2.3.4", 5000)})  # no cookie: the extension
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
        if slots.take():
            break
        time.sleep(0.05)
    else:
        pytest.fail("the answer slot was not given back")
    answers = [r.fields for r in caplog.records if getattr(r, "fields", {}).get("event") == "answer"]
    assert answers == [{"event": "answer", "streamed": True, "outcome": "cancelled", "trace_id": None}]


# ---------------------------------------------------------------- question limits (limits.py)

def one_per_minute(monkeypatch, api_redis):
    monkeypatch.setattr(api, "_limits", QuestionLimits(api_redis, 1, 100, 100, 99, 100))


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
    first, second = TestClient(api.app), TestClient(api.app)
    for browser in (first, second):
        save_year(browser)
        assert browser.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 200
    assert first.post("/ask", json={"q": "vpn", "today": TODAY}).status_code == 429

    body = {"q": "vpn", "year": "Year2", "today": TODAY}  # the extension: no cookie, its id from the server in a header
    extension_a, extension_b = ({"X-Client-Id": new_client_id(TestClient(api.app))} for _ in range(2))
    assert TestClient(api.app).post("/ask", json=body, headers=extension_a).status_code == 200
    assert TestClient(api.app).post("/ask", json=body, headers=extension_b).status_code == 200
    assert TestClient(api.app).post("/ask", json=body, headers=extension_a).status_code == 429


def new_client_id(client) -> str:
    response = client.post("/client-id")
    assert response.status_code == 200
    return response.json()["client_id"]


@pytest.mark.parametrize("made_up", ["not an id", "A" * 22, "A" * 22 + "." + "B" * 43])
def test_without_a_cookie_or_an_id_the_server_signed_the_address_is_the_user(store, seen, monkeypatch, made_up, api_redis):
    """Ids are the server's: one a client makes up (even in the right format) counts as none, so a script that sends
    a new id with every question still gets only the address's limits."""
    one_per_minute(monkeypatch, api_redis)
    body = {"q": "vpn", "year": "Year2", "today": TODAY}
    assert TestClient(api.app).post("/ask", json=body).status_code == 200
    assert TestClient(api.app).post("/ask", json=body, headers={"X-Client-Id": made_up}).status_code == 429


def test_a_made_up_cookie_counts_as_no_user_for_the_limits(store, seen, monkeypatch, api_redis):
    one_per_minute(monkeypatch, api_redis)
    body = {"q": "vpn", "year": "Year2", "today": TODAY}
    assert TestClient(api.app).post("/ask", json=body).status_code == 200
    made_up = TestClient(api.app, cookies={"ragapp_user": "C" * 22})
    assert made_up.post("/ask", json=body).status_code == 429


def test_the_extension_gets_its_id_from_the_server_and_keeps_it(store):
    """POST /client-id: the id sent back unchanged while it is valid; anything else gets a new one."""
    client = TestClient(api.app)
    first = new_client_id(client)
    assert client.post("/client-id", headers={"X-Client-Id": first}).json() == {"client_id": first}
    replaced = client.post("/client-id", headers={"X-Client-Id": "A" * 22}).json()["client_id"]
    assert replaced != "A" * 22 and api._ids.check(replaced) == replaced


def test_new_client_ids_share_the_new_profile_limit_per_address(store, monkeypatch, api_redis):
    """Ids cost a request each, limited per address: a script cannot make itself thousands of users. Keeping an id
    is free."""
    monkeypatch.setattr(api, "_new_ids", RateLimit(api_redis, "new_ids", 2, MINUTE))
    client = TestClient(api.app)
    kept = new_client_id(client)
    assert save_year(TestClient(api.app)).status_code == 200  # a new profile takes the second one
    refused = client.post("/client-id")
    assert refused.status_code == 429 and refused.headers["retry-after"] == "60"
    assert client.post("/client-id", headers={"X-Client-Id": kept}).json() == {"client_id": kept}


@pytest.mark.parametrize("trusted, second_status", [("testclient", 200), ("127.0.0.1", 429)])
def test_behind_a_trusted_proxy_each_student_has_their_own_address(store, seen, monkeypatch, trusted, second_status, api_redis):
    """uvicorn reads X-Forwarded-For only from the addresses in FORWARDED_ALLOW_IPS (README, "Behind a reverse
    proxy"). Trusted, two students behind one proxy are two addresses for the limits; untrusted, the header is
    ignored (anyone can send it) and both count as the proxy."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    monkeypatch.setattr(api, "_limits", QuestionLimits(api_redis, 100, 1000, 1, 5000, 10000))  # one question per address per minute
    proxy = TestClient(ProxyHeadersMiddleware(api.app, trusted_hosts=trusted))  # TestClient connects as "testclient"
    body = {"q": "vpn", "year": "Year2", "today": TODAY}
    assert proxy.post("/ask", json=body, headers={"X-Forwarded-For": "203.0.113.1"}).status_code == 200
    assert proxy.post("/ask", json=body, headers={"X-Forwarded-For": "203.0.113.2"}).status_code == second_status


def test_ipv6_clients_of_one_network_share_the_address_limits(store, seen, monkeypatch, api_redis):
    monkeypatch.setattr(api, "_limits", QuestionLimits(api_redis, 100, 1000, 1, 5000, 10000))  # one question per address per minute
    body = {"q": "vpn", "year": "Year2", "today": TODAY}
    assert TestClient(api.app, client=("2001:db8::1", 5000)).post("/ask", json=body).status_code == 200
    assert TestClient(api.app, client=("2001:db8::2", 5000)).post("/ask", json=body).status_code == 429
    assert TestClient(api.app, client=("2001:db8:0:1::1", 5000)).post("/ask", json=body).status_code == 200


def test_a_refused_question_gives_its_answer_slot_back(client, seen, monkeypatch, api_redis):
    one_per_minute(monkeypatch, api_redis)
    slots = AnswerSlots(api_redis, 1, 60)
    monkeypatch.setattr(api, "_answer_slots", slots)
    save_year(client)
    client.post("/ask", json={"q": "vpn", "today": TODAY})
    assert client.post("/ask/stream", json={"q": "vpn", "today": TODAY}).status_code == 429
    assert slots.take()


def test_a_busy_server_does_not_count_the_question(client, seen, monkeypatch, api_redis):
    """503 means "try again in a few seconds": the retry must not find the minute's question used up."""
    one_per_minute(monkeypatch, api_redis)
    slots = AnswerSlots(api_redis, 1, 60)
    monkeypatch.setattr(api, "_answer_slots", slots)
    save_year(client)
    slot = slots.take()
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


def test_a_bug_in_the_pipeline_is_still_a_500(store, seen):
    save_year(client := TestClient(api.app, raise_server_exceptions=False))
    assert client.post("/ask", json={"q": "crash", "today": TODAY}).status_code == 500


def test_new_profiles_are_limited_per_address_but_returning_students_are_not(store, monkeypatch, api_redis):
    """PUT /profile without a cookie makes a new row: a script could fill the database. A student with a cookie
    only updates their own row, so they are never refused."""
    monkeypatch.setattr(api, "_new_ids", RateLimit(api_redis, "new_ids", 2, MINUTE))
    first, second, third = (TestClient(api.app) for _ in range(3))
    assert save_year(first).status_code == 200 and save_year(second).status_code == 200
    refused = save_year(third)
    assert refused.status_code == 429 and refused.headers["retry-after"] == "60"
    assert refused.json()["detail"] == "Sorry, the study assistant is unavailable right now. Try again in 60 seconds."
    assert "ragapp_user" not in refused.cookies
    assert save_year(first, "Year3").status_code == 200  # returning student: their own row


def test_a_made_up_cookie_counts_as_a_new_profile_and_gets_an_id_from_the_server(store, monkeypatch, api_redis):
    """A script that sends a random well-formed cookie with every PUT must not skip the limit above: a cookie the
    database does not know is counted like no cookie, and replaced by an id the server makes."""
    monkeypatch.setattr(api, "_new_ids", RateLimit(api_redis, "new_ids", 2, MINUTE))
    made_up = [TestClient(api.app, cookies={"ragapp_user": letter * 22}) for letter in "XYZ"]
    first = save_year(made_up[0])
    assert first.status_code == 200 and save_year(made_up[1]).status_code == 200
    assert save_year(made_up[2]).status_code == 429
    assert first.cookies["ragapp_user"] != "X" * 22  # the server's own id
    assert store.get("X" * 22) is None and store.get(first.cookies["ragapp_user"]).year == "Year2"


def test_a_year_from_the_extension_given_last_academic_year_asks_again(client, seen):
    """The extension keeps the year itself (no cookie), so it says which academic year the student gave it in."""
    body = {"q": "vpn", "year": "Year2", "today": TODAY}  # TODAY is in 2026-27
    assert client.post("/ask/stream", json=body | {"year_given_in": "2025-26"}).status_code == 409
    assert client.post("/ask/stream", json=body | {"year_given_in": "2026-27"}).status_code == 200
    assert client.post("/ask", json=body).status_code == 200  # older clients: the year counts as this year's
    assert client.post("/ask", json=body | {"year_given_in": "last year"}).status_code == 422


class RedisDown:
    """A limit whose Redis (REDIS_URL) does not answer."""

    def take(self, *keys):
        raise redis.ConnectionError("Error 10061 connecting to redis:6379")


def test_a_redis_that_is_down_answers_503_and_gives_the_slot_back(client, seen, monkeypatch, api_redis):
    save_year(client)
    slots = AnswerSlots(api_redis, 1, 60)
    monkeypatch.setattr(api, "_answer_slots", slots)
    monkeypatch.setattr(api, "_limits", RedisDown())
    for path in ("/ask", "/ask/stream"):
        response = client.post(path, json={"q": "vpn", "today": TODAY})
        assert response.status_code == 503 and response.headers["retry-after"] == "30"
        assert response.json()["detail"] == "Sorry, the study assistant is unavailable right now. Try again in 30 seconds."
    assert slots.take()  # the slot came back both times
    monkeypatch.setattr(api, "_new_ids", RedisDown())
    assert client.post("/client-id").status_code == 503
