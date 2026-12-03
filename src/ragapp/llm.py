"""The answering LLM, in one place: local Ollama, or the BUas LLM server (an OpenAI-compatible chat API).

Both are LangChain chat models (ChatOllama, ChatOpenAI), so the rest of the code calls one interface:
model.invoke(messages) -> an AIMessage with the reply text and its token counts (usage_metadata).
Both run at temperature 0 and without "thinking", so answers are repeatable and fast. Choose with LLM_BACKEND /
LLM_MODEL (config.py). Errors are raised, never hidden: if the server does not run the chosen model, the call fails
instead of quietly answering with another one.

Time and failures, for both backends:
- deadline(): every call inside it shares one deadline (the API gives each question ANSWER_DEADLINE_SECONDS), so
  however many LLM calls a question makes, it frees its answer slot in time. Each call may take what is left.
- One retry (LLM_RETRIES) after a server problem, inside that deadline, and never once part of the answer was streamed
  (the student would see it twice). The clients' own retries are off: ChatOpenAI's SDK retries twice by default, each
  try with the full timeout, which would ignore the deadline.
- breaker: after LLM_DOWN_AFTER_FAILURES server problems in a row, the server counts as down and every call fails at
  once for LLM_DOWN_SECONDS, instead of each question waiting for its own timeout. A passed deadline is not a server
  problem (a slow answer, or a timeout the deadline cut short): slow but healthy answers never switch the LLM off.
- A server problem that outlasts the retry, an open breaker and a passed deadline all raise LLMUnavailable (the API
  answers 503: try again later). Any other error (a 4xx: wrong model, wrong key) is raised as it is (500: a bug).
"""

import json
import math
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import convert_to_messages, convert_to_openai_messages
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from ragapp import config
from ragapp.outage import server_problem
from ragapp.tracing import record, tracer

RETRY_PAUSE = 1.0  # seconds before the retry: a dropped connection or a busy server often works a moment later


class LLMUnavailable(RuntimeError):
    """No answer from the LLM server in time. reason "llm_down": it failed, or is known to be down (retry_after:
    seconds until it is tried again; 0 = at once); "deadline": the question's deadline has passed."""

    def __init__(self, message: str, retry_after: int = 0, reason: str = "llm_down"):
        super().__init__(message)
        self.retry_after, self.reason = retry_after, reason


class Breaker:
    """Fail fast while the LLM server is known to be down (a "circuit breaker"). After `failures` server problems in
    a row it opens: retry_after() says how long every call is refused. Once that time is over, calls go through
    again; the count is not reset, so one more failure opens it again at once, and one success closes it."""

    def __init__(self, failures: int, seconds: float, clock=time.monotonic):
        self.failures, self.seconds, self.clock = failures, seconds, clock
        self._failed = 0  # server problems in a row
        self._open_until = 0.0  # a clock value; before any failure, every clock reading is past it
        self._lock = threading.Lock()

    def retry_after(self) -> int:
        """Seconds until calls are let through again (rounded up); 0 when they are."""
        with self._lock:
            return max(0, math.ceil(self._open_until - self.clock()))

    def failure(self) -> None:
        with self._lock:
            self._failed += 1
            if self._failed >= self.failures:
                self._open_until = self.clock() + self.seconds

    def success(self) -> None:
        with self._lock:
            self._failed = 0


breaker = Breaker(config.LLM_DOWN_AFTER_FAILURES, config.LLM_DOWN_SECONDS)
_deadline: ContextVar[float | None] = ContextVar("llm_deadline", default=None)  # a time.monotonic() value


@contextmanager
def deadline(seconds: float):
    """Every chat() inside this block (in this thread) must finish within `seconds` of its start, all calls together."""
    token = _deadline.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def _time_left() -> float:
    """Seconds the next call may take: LLM_TIMEOUT, or less when the deadline is nearer."""
    end = _deadline.get()
    left = config.LLM_TIMEOUT if end is None else min(config.LLM_TIMEOUT, end - time.monotonic())
    if left <= 0:
        raise LLMUnavailable("the question's deadline passed before the LLM answered", reason="deadline")
    return left


def chat_model() -> BaseChatModel:
    """The chat model LLM_BACKEND / LLM_MODEL choose (one per setting per process: it keeps its HTTP connection)."""
    return _build(config.LLM_BACKEND, config.LLM_MODEL, config.BUAS_LLM_BASE_URL, config.BUAS_LLM_API_KEY)


@lru_cache(maxsize=4)
def _build(backend: str, model: str, base_url: str, api_key: str) -> BaseChatModel:
    if backend == "ollama":
        # reasoning=False: qwen3 can "think" first; off = faster answers.
        # One num_ctx everywhere, so Ollama doesn't reload the model.
        return ChatOllama(model=model, temperature=0, num_ctx=8192, reasoning=False,
                          client_kwargs={"timeout": config.LLM_TIMEOUT})
    if backend == "buas":
        if not (base_url and api_key):
            raise RuntimeError("LLM_BACKEND=buas needs BUAS_LLM_BASE_URL and BUAS_LLM_API_KEY in the .env file")
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=0,
            timeout=config.LLM_TIMEOUT,
            max_retries=0,  # chat() retries, within the question's deadline (the SDK's default is 2 retries)
            # Fields for this vLLM-style server, sent as they are. (ChatOpenAI would rename max_tokens to OpenAI's
            # newer max_completion_tokens; extra_body keeps the request the server has always received.)
            extra_body={
                "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False},  # as reasoning=False locally
                "reasoning_effort": "low",  # for models that always reason (from the server's example)
            },
        )
    raise ValueError(f"Unknown LLM_BACKEND {backend!r}: use 'ollama' or 'buas'")


def chat(messages, on_token=None) -> str:
    """Send chat messages (LangChain messages, or [{"role": ..., "content": ...}]) and return the reply text.
    on_token(text): called with each piece of the reply as the model writes it (streaming); the full text is
    still returned at the end.

    Traced as one "generation" step: the model and the token counts the backend reports (the prompt and the reply
    only with TRACE_CONTENT=1)."""
    with tracer.start_as_current_span("llm") as span:
        span.set_attribute("langfuse.observation.model.name", config.LLM_MODEL)
        span.set_attribute("gen_ai.request.model", config.LLM_MODEL)
        messages = convert_to_messages(messages)
        record(span, "generation", input=convert_to_openai_messages(messages), content=True, backend=config.LLM_BACKEND)
        try:
            reply = _call(messages, on_token)
        except openai.APIStatusError as error:  # a 4xx (server problems are LLMUnavailable by now)
            raise RuntimeError(f"BUas LLM server: {_describe(error)}") from error
        text = (reply.content or "").strip() if reply else ""
        usage = reply.usage_metadata if reply else None  # None when the backend reports no token counts
        if usage:
            span.set_attribute("langfuse.observation.usage_details",
                               json.dumps({"input": usage["input_tokens"], "output": usage["output_tokens"]}))
            span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
            span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
        record(span, output=text, content=True)
        return text


def _call(messages, on_token):
    """The model's reply message: at most 1 + LLM_RETRIES tries, while the breaker is closed and time is left."""
    for attempt in range(config.LLM_RETRIES + 1):
        if wait := breaker.retry_after():
            raise LLMUnavailable("the LLM server is down", retry_after=wait)
        seconds = _time_left()  # raises once the deadline passed (slow earlier steps: not the server's failure)
        streamed = []  # pieces already handed to on_token in this try
        try:
            reply = _once(messages, on_token, seconds, streamed)
        except LLMUnavailable:  # a stream too slow for the deadline: the server answers, just not in time
            raise
        except Exception as error:
            if not server_problem(error):
                raise
            if _timed_out(error) and (given := _call_timeout(seconds)) is not None and given < config.LLM_TIMEOUT:
                # The deadline cut this call's timeout short: a busy but healthy server can be silent that long. The
                # question ran out of time; that says nothing about the server, and no time is left for a retry.
                raise LLMUnavailable("the question's deadline passed while waiting for the LLM",
                                     reason="deadline") from error
            breaker.failure()  # a real server problem: no connection, 429, 5xx, or silent for the whole LLM_TIMEOUT
            if streamed or attempt == config.LLM_RETRIES:
                raise LLMUnavailable(f"LLM server: {_describe(error)}", retry_after=breaker.retry_after()) from error
            time.sleep(min(RETRY_PAUSE, max(0.0, _time_left() - 1)))  # _time_left raises once the deadline passed
            continue
        breaker.success()
        return reply


def _describe(error: Exception) -> str:
    """What went wrong. The SDK's message for an HTTP error is only "Error code: 404": add what the server said."""
    if isinstance(error, openai.APIStatusError):
        return f"{error.status_code} {error.response.text[:300]}"
    return type(error).__name__


def _timed_out(error: BaseException | None) -> bool:
    """Did the call fail by waiting too long (also when a client library wrapped the timeout in its own error)?"""
    while error is not None:
        if isinstance(error, (TimeoutError, httpx.TimeoutException, openai.APITimeoutError)):
            return True
        error = error.__cause__ or error.__context__
    return False


def _call_timeout(seconds: float) -> float | None:
    """The timeout a try is given: BUas takes one per request; Ollama's client has its fixed LLM_TIMEOUT (None)."""
    return seconds if config.LLM_BACKEND == "buas" else None


def _once(messages, on_token, seconds: float, streamed: list):
    """One try, given `seconds`. BUas: the request's own timeout. Ollama's client has one fixed timeout
    (LLM_TIMEOUT): for it, a streamed answer is stopped between pieces once the time is up."""
    end = time.monotonic() + seconds
    timeout = _call_timeout(seconds)
    kwargs = {} if timeout is None else {"timeout": timeout}
    if not on_token:
        return chat_model().invoke(messages, **kwargs)
    reply = None  # stream: the chunks add up to the same message invoke() returns
    for chunk in chat_model().stream(messages, **kwargs):
        if chunk.content:
            streamed.append(chunk.content)
            on_token(chunk.content)
        reply = chunk if reply is None else reply + chunk
        if time.monotonic() > end:
            raise LLMUnavailable("the question's deadline passed while the LLM was answering", reason="deadline")
    return reply
