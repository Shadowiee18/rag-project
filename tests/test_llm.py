"""The answering LLM can run locally (Ollama) or on the BUas LLM server. No network or model is used here."""

import json
import os

import httpx2
import openai
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, convert_to_openai_messages
from langchain_ollama import ChatOllama

import ragapp.generate as generate
import ragapp.llm as llm
from ragapp import config

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def fresh_models():
    """Every test builds its own chat model from the config it sets."""
    llm._build.cache_clear()
    yield
    llm._build.cache_clear()


def test_ollama_backend_settings(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "LLM_MODEL", "qwen3:8b")
    model = llm.chat_model()
    assert isinstance(model, ChatOllama) and model.model == "qwen3:8b"
    assert model.temperature == 0 and model.reasoning is False and model.num_ctx == 8192


def test_both_backends_give_up_after_the_llm_timeout(monkeypatch, buas):
    """Ollama's own client waits forever by default: a stuck model would hold a question (and its slot) for good."""
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    ollama_http = llm.chat_model()._client._client  # ChatOllama -> ollama.Client -> its httpx client
    assert ollama_http.timeout.read == config.LLM_TIMEOUT
    monkeypatch.setattr(config, "LLM_BACKEND", "buas")
    assert llm.chat_model().request_timeout == config.LLM_TIMEOUT


def test_chat_returns_the_stripped_reply_text(monkeypatch):
    seen = []
    fake = type("Fake", (), {"invoke": lambda self, messages, **kw: seen.append(messages) or AIMessage(content=" answer ")})
    monkeypatch.setattr(llm, "chat_model", lambda: fake())
    assert llm.chat(MESSAGES) == "answer"
    assert convert_to_openai_messages(seen[0]) == MESSAGES


@pytest.fixture
def buas(monkeypatch):
    """The BUas backend with the HTTP layer replaced: returns respond(status, body), which records what was sent."""
    monkeypatch.setattr(config, "LLM_BACKEND", "buas")
    monkeypatch.setattr(config, "LLM_MODEL", "Some-Model")
    monkeypatch.setattr(config, "BUAS_LLM_BASE_URL", "https://llm.example/v1/")
    monkeypatch.setattr(config, "BUAS_LLM_API_KEY", "test-key")

    def respond(status: int, body: dict) -> dict:
        sent = {}

        def send(self, request, **kwargs):
            sent.update(url=str(request.url), auth=request.headers.get("authorization"),
                        json=json.loads(request.content))
            return httpx2.Response(status, json=body, request=request)

        monkeypatch.setattr(httpx2.Client, "send", send)
        return sent

    return respond


def test_buas_backend_sends_the_same_openai_style_request(buas):
    sent = buas(200, {"choices": [{"message": {"role": "assistant", "content": " answer "}}]})
    assert llm.chat(MESSAGES) == "answer"
    assert sent["url"] == "https://llm.example/v1/chat/completions"
    assert sent["auth"] == "Bearer test-key"
    body = sent["json"]
    assert body["model"] == "Some-Model" and body["messages"] == MESSAGES and body["temperature"] == 0
    assert body["max_tokens"] == 1024 and "max_completion_tokens" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}  # same choice as reasoning=False locally
    assert body["reasoning_effort"] == "low"


def test_buas_empty_content_is_an_empty_answer(buas):
    buas(200, {"choices": [{"message": {"role": "assistant", "content": None}}]})
    assert llm.chat(MESSAGES) == ""


def test_buas_error_is_raised_not_hidden(buas):
    """A model the server is not running must fail loudly, never fall back to another model quietly."""
    buas(404, {"detail": "No active server provides model 'Some-Model'"})
    with pytest.raises(RuntimeError, match="404.*No active server"):
        llm.chat(MESSAGES)


def test_buas_without_a_key_says_where_to_put_it(buas, monkeypatch):
    monkeypatch.setattr(config, "BUAS_LLM_API_KEY", "")
    with pytest.raises(RuntimeError, match=r"\.env"):
        llm.chat(MESSAGES)


def test_unknown_backend(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "cloud")
    with pytest.raises(ValueError, match="LLM_BACKEND"):
        llm.chat(MESSAGES)


def test_generate_sends_system_and_user_messages(monkeypatch):
    seen = []
    monkeypatch.setattr(generate.llm, "chat", lambda messages, on_token=None: seen.append(convert_to_openai_messages(messages)) or "It is due Friday [1].")
    answer = generate.generate("when is it due", [{"title": "T", "text": "due Friday"}])
    assert answer == "It is due Friday [1]."
    assert [m["role"] for m in seen[0]] == ["system", "user"]
    assert seen[0][0]["content"] == generate.SYSTEM_PROMPT


def test_env_file_is_read_without_overriding_real_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# a comment\n\nRAG_TEST_A=one\nRAG_TEST_B = "two"\nRAG_TEST_C=three=3\nnot a setting\n')
    monkeypatch.setenv("RAG_TEST_A", "already set")
    monkeypatch.delenv("RAG_TEST_B", raising=False)
    monkeypatch.delenv("RAG_TEST_C", raising=False)
    config.load_env_file(env)
    assert os.environ["RAG_TEST_A"] == "already set"
    assert os.environ["RAG_TEST_B"] == "two"
    assert os.environ["RAG_TEST_C"] == "three=3"
    monkeypatch.delenv("RAG_TEST_B")
    monkeypatch.delenv("RAG_TEST_C")


def test_missing_env_file_is_fine(tmp_path):
    config.load_env_file(tmp_path / "nothing.env")


def test_without_calendar_facts_the_plain_prompt_is_sent(monkeypatch):
    seen = []
    monkeypatch.setattr(generate.llm, "chat", lambda messages, on_token=None: seen.append(convert_to_openai_messages(messages)) or "ok")
    generate.generate("which week is it", [{"title": "T", "text": "x"}], student="Today is ...")
    assert seen[0][0]["content"] == generate.SYSTEM_PROMPT


def test_chat_streams_pieces_and_returns_the_full_text(monkeypatch):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import ragapp.llm as llm

    fake = GenericFakeChatModel(messages=iter([AIMessage(content="Friday the 4th [1]")]))
    monkeypatch.setattr(llm, "chat_model", lambda: fake)
    pieces = []
    assert llm.chat([{"role": "user", "content": "when?"}], on_token=pieces.append) == "Friday the 4th [1]"
    assert len(pieces) > 1 and "".join(pieces) == "Friday the 4th [1]"


# ---------------------------------------------------------------- deadline, retries, breaker

REQUEST = httpx2.Request("POST", "https://llm.example/v1/chat/completions")


def status_error(cls, status: int):
    return cls(f"Error code: {status}", response=httpx2.Response(status, request=REQUEST), body=None)


class FakeModel:
    """A chat model: each try first raises the next of `errors` (if any is left), else answers "Friday" in two
    pieces. `timeouts` records the timeout each try was given (None: no per-call timeout)."""

    def __init__(self, errors=()):
        self.errors, self.timeouts = list(errors), []

    def _try(self, kwargs):
        self.timeouts.append(kwargs.get("timeout"))
        if self.errors:
            raise self.errors.pop(0)

    def invoke(self, messages, **kwargs):
        self._try(kwargs)
        return AIMessage(content="Friday")

    def stream(self, messages, **kwargs):
        self._try(kwargs)
        yield AIMessageChunk(content="Fri")
        yield AIMessageChunk(content="day")


@pytest.fixture
def model(monkeypatch):
    """model(errors) installs a FakeModel as the BUas backend and returns it."""
    monkeypatch.setattr(config, "LLM_BACKEND", "buas")

    def install(errors=()):
        fake = FakeModel(errors)
        monkeypatch.setattr(llm, "chat_model", lambda: fake)
        return fake

    return install


@pytest.fixture
def clock(monkeypatch):
    """A clock the test moves by hand: clock[0] is time.monotonic() in llm.py."""
    now = [1000.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: now[0])
    return now


def test_the_openai_client_does_not_retry_on_its_own(buas):
    """The SDK's default is 2 retries, each with the full timeout: up to 3 x LLM_TIMEOUT for one call, whatever the
    question's deadline. chat() does the retrying instead."""
    assert llm.chat_model().max_retries == 0


def test_a_server_problem_is_tried_once_more(model):
    fake = model([openai.APIConnectionError(request=REQUEST)])
    assert llm.chat(MESSAGES) == "Friday"
    assert len(fake.timeouts) == 2


def test_a_request_error_is_not_retried_and_does_not_count_the_server_as_down(model):
    """A 4xx (here 400) would fail again: raised at once."""
    fake = model([status_error(openai.BadRequestError, 400)] * 3)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="400") as failed:
            llm.chat(MESSAGES)
        assert not isinstance(failed.value, llm.LLMUnavailable)  # an error in the request: 500, not "try again later"
    assert len(fake.timeouts) == 3 and llm.breaker.retry_after() == 0


def test_no_retry_once_part_of_the_answer_was_streamed(model):
    """The student already sees "Fri": a retry would show the answer twice."""
    fake = model()

    def dropped(messages, **kwargs):
        fake.timeouts.append(kwargs.get("timeout"))
        yield AIMessageChunk(content="Fri")
        raise ConnectionError("dropped")

    fake.stream = dropped
    pieces = []
    with pytest.raises(llm.LLMUnavailable):
        llm.chat(MESSAGES, on_token=pieces.append)
    assert pieces == ["Fri"] and len(fake.timeouts) == 1


def test_a_server_problem_after_the_retry_is_unavailable_not_an_error(model):
    """The API turns LLMUnavailable into 503 with Retry-After: a server that fails twice is down for now, not a bug."""
    model([openai.APIConnectionError(request=REQUEST)] * 2)
    with pytest.raises(llm.LLMUnavailable, match="APIConnectionError"):
        llm.chat(MESSAGES)


def test_calls_in_one_deadline_share_it(model, clock):
    """Each call gets only the time left: a question's 2-3 LLM calls together stay within its deadline."""
    fake = model()
    with llm.deadline(50):
        llm.chat(MESSAGES)
        clock[0] += 30  # the first call (and the search) took 30 s
        llm.chat(MESSAGES)
        clock[0] += 25
        with pytest.raises(llm.LLMUnavailable, match="deadline"):
            llm.chat(MESSAGES)  # no time left: no call is made
    assert fake.timeouts == [50, 20]
    assert llm.breaker.retry_after() == 0  # a deadline passed before a call is not the server's failure
    llm.chat(MESSAGES)  # outside a deadline: the plain timeout
    assert fake.timeouts[-1] == config.LLM_TIMEOUT


def test_a_stream_is_stopped_between_pieces_when_the_deadline_passes(model, clock, monkeypatch):
    """Ollama's client has one fixed timeout per read, so a server that keeps sending slowly is stopped by chat()."""
    fake = model()
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")

    def slow(messages, **kwargs):
        fake.timeouts.append(kwargs.get("timeout"))
        for piece in ("Fri", "day", "!"):
            clock[0] += 6
            yield AIMessageChunk(content=piece)

    fake.stream = slow
    pieces = []
    with llm.deadline(10), pytest.raises(llm.LLMUnavailable, match="deadline"):
        llm.chat(MESSAGES, on_token=pieces.append)
    assert pieces == ["Fri", "day"] and fake.timeouts == [None]  # Ollama: no per-call timeout to pass


def test_the_server_counts_as_down_after_failures_in_a_row_then_is_tried_again(model, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(llm, "breaker", llm.Breaker(3, 30, clock=lambda: now[0]))
    fake = model([status_error(openai.InternalServerError, 503)] * 3)
    with pytest.raises(llm.LLMUnavailable, match="503") as failed:
        llm.chat(MESSAGES)  # tried twice: 2 failures
    assert failed.value.retry_after == 0  # not down yet: the student may try again at once
    with pytest.raises(llm.LLMUnavailable):
        llm.chat(MESSAGES)  # its first try is the 3rd failure in a row: the server counts as down, the retry is refused
    assert len(fake.timeouts) == 3
    with pytest.raises(llm.LLMUnavailable) as refused:
        llm.chat(MESSAGES)
    assert refused.value.retry_after == 30 and len(fake.timeouts) == 3  # refused at once: no call made
    now[0] += 31
    assert llm.chat(MESSAGES) == "Friday"  # tried again after the pause, and it answers
    assert len(fake.timeouts) == 4 and llm.breaker.retry_after() == 0


def test_slow_but_healthy_answers_do_not_count_the_server_as_down(model, clock, monkeypatch):
    """Answers that keep coming but are too slow for the deadline say the server is busy, not down: three in a row
    must not give every student 503 for LLM_DOWN_SECONDS."""
    fake = model()
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")

    def slow(messages, **kwargs):
        for piece in ("Fri", "day"):
            clock[0] += 6
            yield AIMessageChunk(content=piece)

    fake.stream = slow
    for _ in range(config.LLM_DOWN_AFTER_FAILURES):
        with llm.deadline(10), pytest.raises(llm.LLMUnavailable, match="deadline"):
            llm.chat(MESSAGES, on_token=lambda piece: None)
    assert llm.breaker.retry_after() == 0


def test_a_timeout_the_deadline_cut_short_is_a_passed_deadline_not_a_server_failure(model, clock):
    """BUas: a call with 10 s left gets a 10 s timeout. A busy but healthy server can be silent that long, so the
    timeout says only that the question ran out of time: no retry (no time left) and not counted against the server."""
    fake = model([openai.APITimeoutError(request=REQUEST)] * config.LLM_DOWN_AFTER_FAILURES)
    for _ in range(config.LLM_DOWN_AFTER_FAILURES):
        with llm.deadline(10), pytest.raises(llm.LLMUnavailable) as failed:
            llm.chat(MESSAGES)
        assert failed.value.reason == "deadline"
    assert fake.timeouts == [10] * config.LLM_DOWN_AFTER_FAILURES and llm.breaker.retry_after() == 0


def test_a_server_silent_for_the_whole_llm_timeout_still_counts_as_down(model):
    """Given its full LLM_TIMEOUT, a silent server is a server problem: retried once, and counted."""
    fake = model([openai.APITimeoutError(request=REQUEST)] * 4)
    for _ in range(2):  # 2 calls x 2 tries = 4 failures: the 3rd opens the breaker and refuses the 4th try
        with pytest.raises(llm.LLMUnavailable) as failed:
            llm.chat(MESSAGES)
        assert failed.value.reason == "llm_down"
    assert fake.timeouts == [config.LLM_TIMEOUT] * 3 and llm.breaker.retry_after() > 0
