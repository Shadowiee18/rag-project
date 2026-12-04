"""The load test script (loadtest/students.py): how it times one streamed question, and what it reports per level."""

import asyncio
import json

import httpx

from students import Result, ask, percentile, summarize


def _ask(handler) -> Result:
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await ask(client, "http://app", "CODE", "when is the exam?")
    return asyncio.run(go())


def test_an_answered_question_is_timed_to_its_first_word_and_its_end():
    seen = {}

    def handler(request):
        seen.update(path=request.url.path, code=request.headers["X-Invite-Code"], body=json.loads(request.content))
        events = [{"type": "sources"}, {"type": "token", "text": "In"}, {"type": "token", "text": " week 8"},
                  {"type": "done", "answer": "In week 8"}]
        return httpx.Response(200, text="".join(json.dumps(e) + "\n" for e in events))

    result = _ask(handler)
    assert seen == {"path": "/ask/stream", "code": "CODE", "body": {"q": "when is the exam?", "year": "Year2"}}
    assert result.outcome == "answered"
    assert 0 <= result.first_word_s <= result.total_s


def test_a_refusal_keeps_its_status_and_retry_after():
    result = _ask(lambda request: httpx.Response(503, headers={"Retry-After": "5"}, json={"detail": "busy"}))
    assert (result.outcome, result.first_word_s, result.retry_after) == ("503", None, 5)


def test_an_error_event_is_not_an_answer():
    result = _ask(lambda request: httpx.Response(200, text=json.dumps({"type": "error", "message": "x"}) + "\n"))
    assert result.outcome == "error"


def test_percentile():
    assert percentile([], 95) is None
    assert percentile([3.0], 95) == 3.0
    assert percentile([float(n) for n in range(1, 101)], 95) == 95.05
    assert percentile([float(n) for n in range(1, 101)], 50) == 50.5


def test_summary_counts_refusals_and_times_only_answers():
    results = [Result("answered", 4.0, 1.0), Result("answered", 6.0, 2.0), Result("503", 0.01, retry_after=5),
               Result("503", 0.02, retry_after=5)]
    summary = summarize(4, results, seconds=60)
    assert summary == {
        "users": 4, "questions": 4, "outcomes": {"503": 2, "answered": 2}, "refused_share": 0.5,
        "answers_per_minute": 2.0, "answer_s": {"p50": 5.0, "p95": 5.9}, "first_word_s": {"p50": 1.5, "p95": 1.95},
    }


def test_a_connection_that_fails_is_counted_and_does_not_stop_the_test():
    """E.g. the server closed a kept-alive connection just as the next question was sent on it."""
    def handler(request):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    result = _ask(handler)
    assert (result.outcome, result.first_word_s, result.retry_after) == ("disconnected", None, 0)
