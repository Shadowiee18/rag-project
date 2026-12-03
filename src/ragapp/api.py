"""HTTP API for the RAG system.

Run:  uv run uvicorn ragapp.api:app --reload    then open http://127.0.0.1:8000 (chat), or /docs (the API) with API_DOCS=1

Each browser gets a random id in a cookie the first time it saves a study year (PUT /profile); the browser extension,
which gets no cookie, asks for one (POST /client-id) and sends it as a header. The server signs every id it makes
(ids.py), and the limits and profiles count only those: anything else counts as no id, so the address is the user.
The year is kept on the server (profile_store.py); the block and week come from today's date.

Follow-up questions: POST /ask sends the earlier turns of the chat along with the question. The server keeps no
chat state, so any server instance can answer any request; the chat page holds the conversation.
POST /ask/stream takes the same body and sends the answer while it is written (one JSON object per line).
"""

import asyncio
import json
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
import redis

from ragapp import clock, config, llm, logs, metrics, profile_store, shared_state
from ragapp.bm25 import load_bm25
from ragapp.colbert import load_colbert
from ragapp.health import health as check_health
from ragapp.ids import IdSigner
from ragapp.limits import address_key, duration
from ragapp.outage import server_problem
from ragapp.profile import academic_year, status, student_context
from ragapp.profile_store import ProfileStore
from ragapp.rag import answer
from ragapp.security_headers import SecurityHeaders, page_policy
from ragapp.tracing import setup as setup_tracing

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs before the API takes its first request: load the keyword (BM25) and reranker (ColBERT) models now, not
    on the first question. That question no longer waits for them, two first questions at once can't each load them,
    and missing model files stop the start with an error instead of failing a student's question."""
    load_bm25()
    load_colbert()
    yield


# /docs, /redoc and /openapi.json list every route and field: only with API_DOCS=1 (openapi_url=None turns all three off)
app = FastAPI(title="ADS & AI study assistant", lifespan=lifespan,
              openapi_url="/openapi.json" if config.API_DOCS else None,
              max_body_size=config.MAX_REQUEST_BYTES)  # 413 past it, counted as the bytes arrive
setup_tracing()  # TRACING=1: every /ask becomes a trace (see tracing.py)
logs.setup()  # one JSON log line per request and per answer, no user content (logs.py)
app.add_middleware(logs.RequestLog)
app.add_middleware(SecurityHeaders, no_policy=(app.docs_url, app.redoc_url) if config.API_DOCS else ())
CHAT_PAGE = Path(__file__).with_name("chat.html")
CHAT_POLICY = page_policy(CHAT_PAGE.read_text(encoding="utf-8"))

COOKIE = "ragapp_user"
CLIENT_ID = "X-Client-Id"  # the browser extension's id (it gets no cookie; POST /client-id), for the question limits


def _id_signer() -> IdSigner:
    if config.ID_SECRET:
        return IdSigner(config.ID_SECRET)
    logs.log.warning("ID_SECRET is not set: user ids are signed with a random secret that ends at a restart "
                     "(README, \"Running it\")")
    return IdSigner(secrets.token_urlsafe(32))


_ids = _id_signer()

Year = Literal["Year1", "Year2", "Year3"]
Block = Literal["BlockA", "BlockB", "BlockC", "BlockD", "Semester1", "Semester2"]

# The state several copies of the API share, in Redis (shared_state.py)
_redis = shared_state.client()
# Answers in progress (config.MAX_CONCURRENT_ANSWERS, answer_slots.py). A question that finds no free slot gets 503.
_answer_slots = shared_state.answer_slots(_redis)
_limits = shared_state.question_limits(_redis)
# New ids per network address: a new profile (PUT /profile without a valid cookie) or a new extension id (POST
# /client-id). Each id is a user for the per-user limits and may become a database row, so a script that asks for
# ids runs into this limit. A student or extension that sends back a valid id keeps it and is never counted.
_new_ids = shared_state.new_id_limit(_redis)


def _new_id(request: Request) -> str:
    """A new signed id, or 429 past the address's limit of new ids."""
    if wait := _new_ids.take(_address(request)):
        metrics.refusal(429, "new_id_limit")
        # GOV.UK's "service unavailable" wording: the student needs to know when, not about this limit
        raise HTTPException(429, f"Sorry, the study assistant is unavailable right now. Try again in "
                                 f"{duration(wait)}.", headers={"Retry-After": str(wait)})
    return _ids.new()


def _unavailable(seconds: int, reason: str) -> HTTPException:
    """503 for a student: when to try again. reason: for the metrics (busy, llm_down, deadline, service_down, ...)."""
    metrics.refusal(503, reason)
    # The wording of GOV.UK's tested "service unavailable" pattern ("Sorry, the service is unavailable" + when).
    when = duration(seconds) if seconds > 5 else "a few seconds"
    return HTTPException(503, f"Sorry, the study assistant is unavailable right now. Try again in {when}.",
                         headers={"Retry-After": str(max(seconds, 5))})


@app.exception_handler(redis.RedisError)
async def _shared_state_down(request: Request, error: redis.RedisError) -> JSONResponse:
    """Redis (REDIS_URL: limits, answer slots, profiles) did not answer: 503 with when to try again, as when the LLM
    server is down, instead of a bare 500. The error's type only: its message names Redis's address."""
    logs.log.warning("redis unavailable: %s", type(error).__name__)
    down = _unavailable(30, "redis_down")
    return JSONResponse({"detail": down.detail}, status_code=503, headers=down.headers)


def _outage(error: Exception) -> HTTPException | None:
    """503 when the answer failed because a service it needs did not answer: the LLM server (llm.LLMUnavailable:
    down, or past the question's deadline), Ollama's embeddings or Qdrant (outage.server_problem). None for any
    other error: a bug, which stays a 500."""
    if isinstance(error, llm.LLMUnavailable):
        return _unavailable(error.retry_after, error.reason)
    if server_problem(error):
        logs.log.warning("service unavailable: %s", type(error).__name__)
        return _unavailable(30, "service_down")
    return None


def _take_slot() -> str:
    if not (slot := _answer_slots.take()):
        raise _unavailable(5, "busy")
    return slot


def _start_answer(request: Request) -> str:
    """503 at once while the LLM server is known to be down (llm.breaker); else take an answer slot (503 when none
    is free), then count the question against the limits (429, and the slot goes back). In this order, a 503 costs
    the student none of their questions: the retry it asks for is free. Returns the slot, to give back when done."""
    if wait := llm.breaker.retry_after():
        raise _unavailable(wait, "llm_down")
    slot = _take_slot()
    try:
        refusal = _limits.take(_asker(request), _address(request))
    except Exception:  # Redis down (503, _shared_state_down): the slot goes back, or runs out if Redis is gone
        _answer_slots.give_back(slot)
        raise
    if refusal:
        _answer_slots.give_back(slot)
        metrics.refusal(429, "question_limit")
        raise HTTPException(429, refusal.message, headers={"Retry-After": str(refusal.retry_after)})
    return slot


def _address(request: Request) -> str:
    """Where the connection comes from, as the per-address limits count it (an IPv6 address as its /64 network).
    Behind a reverse proxy this is the proxy, unless uvicorn is told to trust the proxy's forwarded-for header."""
    return address_key(request.client.host) if request.client else "unknown"


def _asker(request: Request) -> str:
    """Who the limits count the question for: the browser's cookie id, else the extension's id (CLIENT_ID header),
    else the network address. Only ids this server signed count."""
    return _user_id(request) or _ids.check(request.headers.get(CLIENT_ID)) or _address(request)


def _date(today: date | None) -> date:
    """The real date, or the client's `today` when TEST_OVERRIDES=1 (403 otherwise: a test hook, not a feature)."""
    if today is not None and not config.TEST_OVERRIDES:
        raise HTTPException(403, "'today' is a test override; the server runs with TEST_OVERRIDES=0.")
    return today or clock.today()


class _Cancelled(Exception):
    """The client left during a streamed answer: the pipeline stops at its next step or answer piece."""


@lru_cache(maxsize=1)
def get_store() -> ProfileStore:
    return shared_state.profiles(_redis)


Store = Annotated[ProfileStore, Depends(get_store)]


def _user_id(request: Request) -> str | None:
    """The browser's id, or None without a cookie this server signed."""
    return _ids.check(request.cookies.get(COOKIE))


def _saved(request: Request, store: ProfileStore) -> tuple[str, str]:
    """(year, academic year it was given in) from the saved profile; ("", "") without one."""
    user = _user_id(request)
    saved = store.get(user) if user else None
    return (saved.year, saved.given_in) if saved else ("", "")


@app.get("/", include_in_schema=False)
def chat_page():
    """The chat page: asks the study year once, then sends questions to /ask."""
    return FileResponse(CHAT_PAGE, headers={"Content-Security-Policy": CHAT_POLICY})


@app.get("/health")
async def health():
    """Whether Qdrant, Ollama and the LLM server are reachable and have what a question needs (see health.py).
    503 when one is not, so a load balancer or uptime check can act on the status code alone; also 503
    {"status": "checking"} until the first check is done. The result can be up to ~1 minute old ("age_s"): it is
    refreshed in the background, so this route never waits (and runs on the event loop, holding no worker thread)."""
    result = check_health()
    if result is None:
        return JSONResponse({"status": "checking"}, status_code=503, headers={"Retry-After": "5"})
    return JSONResponse(result, status_code=200 if result["status"] == "ok" else 503)


@app.get("/metrics", include_in_schema=False)
async def metrics_page():
    """Counts and timings in Prometheus' text format, for a Prometheus server to scrape (metrics.py). No user content.
    (A route, not app.mount(make_asgi_app()): a mount answers only /metrics/ and redirects /metrics to it.)"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health/live")
async def live():
    """Is this API process up and answering requests? Asks no other service (cheap enough for a check every few
    seconds): for Docker's health check, which the proxy waits for before it starts. (Docker restarts a container
    only when its process exits, not when it is unhealthy.) Whether a question can be answered is /health."""
    return {"status": "ok"}


@app.get("/profile")
def get_profile(request: Request, store: Store, today: date | None = None):
    """Whether to ask the study year (none saved, or saved in another academic year), and where the student is."""
    return status(*_saved(request, store), _date(today))


class ProfileIn(BaseModel):
    year: Year


@app.put("/profile")
def put_profile(body: ProfileIn, request: Request, response: Response, store: Store, today: date | None = None):
    """Save the study year for the current academic year. today: test override (TEST_OVERRIDES=1)."""
    today = _date(today)
    user = _user_id(request) or _new_id(request)  # no cookie, or one this server did not sign: a new id, counted
    store.save(user, body.year, academic_year(today))
    response.set_cookie(COOKIE, user, max_age=profile_store.DAYS * 24 * 3600, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https")
    return status(body.year, academic_year(today), today)


@app.delete("/profile", status_code=204)
def delete_profile(request: Request, response: Response, store: Store):
    """Forget me: delete the saved profile and the cookie that names it. The question limits' counters for the id stay
    until they expire (within a day): deleting them would hand out their questions again."""
    user = _user_id(request)
    if user:
        store.delete(user)
    response.delete_cookie(COOKIE, httponly=True, samesite="lax", secure=request.url.scheme == "https")


@app.post("/client-id")
def client_id(request: Request):
    """An id for a client that gets no cookie (the browser extension), to send as the X-Client-Id header, so the
    question limits count it as one user. Send the id you have: a valid one comes back unchanged and costs nothing;
    without one (or with one this server did not sign) you get a new one, limited per network address (429)."""
    return {"client_id": _ids.check(request.headers.get(CLIENT_ID)) or _new_id(request)}


class Turn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(default="", max_length=8000)


class AskIn(BaseModel):
    q: str = Field(min_length=1, max_length=2000)  # a long question costs every step
    history: list[Turn] = Field(default=[], max_length=20)  # earlier turns, oldest first (only the last few are used)
    # Passages the model reads. At most TOP_K, the evaluated setting: with NEIGHBOURS=1 each passage is up to 3 chunks
    # (~870 tokens typically, 1,623 at most), and more of them can overflow the local model's 8,192 tokens (config.py).
    k: int = Field(default=config.TOP_K, ge=1, le=config.TOP_K)
    year: Year | None = None
    # With `year`, from a client that keeps the year itself (the extension): the academic year it was given in
    # ("2026-27"). From an earlier academic year: 409, so the client asks again (as the cookie profile does).
    # Left out, the year counts as this academic year's.
    year_given_in: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}$")
    block: Block | None = None
    today: date | None = None


class Source(BaseModel):
    number: int  # as the answer cites it: [1], [2], ...
    doc_id: str
    title: str
    source: str  # the page's URL
    score: float


class AskOut(BaseModel):
    """What POST /ask sends back: the fields the stream sends too, and only those. The pipeline's result also holds
    the passages the model read (full course text, from login-protected pages), the search query and the calendar
    facts; FastAPI leaves out every field this model does not name, so those stay on the server."""
    standalone_question: str
    answer: str
    sources: list[Source]
    timing_s: dict[str, float]
    trace_id: str | None
    student: dict


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn, request: Request, store: Store):
    """Answer a question, with the earlier turns of the chat, so a follow-up ("and when is it due?") can be understood.
    The study year comes from the saved profile (or `year`, for clients without the cookie), the block from
    today's date. block / today: test overrides (TEST_OVERRIDES=1, else 403).
    409 when the year must be asked first (none saved, or saved in an earlier academic year).
    503 when MAX_CONCURRENT_ANSWERS questions are already being answered, while the LLM server is known to be down,
    or when the answer is not done within ANSWER_DEADLINE_SECONDS.
    429 past a question limit (limits.py), with Retry-After and a message saying when to try again."""
    history = [turn.model_dump() for turn in body.history]
    return _ask(body.q, request, store, body.k, body.year, body.block, body.today, history, body.year_given_in)


@app.post("/ask/stream")
async def ask_stream(body: AskIn, request: Request, store: Store):
    """As POST /ask, but the answer arrives while it is written: application/x-ndjson, one JSON object per line:
    {"type": "sources", "standalone_question", "sources"} when the passages are chosen, then {"type": "token",
    "text"} pieces, then {"type": "done", "answer", "timing_s", "trace_id", "student"} (or {"type": "error"}).
    If the client leaves, the answer stops at its next piece: the model's stream is closed, no more LLM work."""
    # 409/403 before streaming starts. _student reads the profile from Redis, which blocks: in a worker thread, so
    # the event loop keeps serving every other request meanwhile.
    student, where = await run_in_threadpool(_student, request, store, body.year, body.block, body.today,
                                             body.year_given_in)
    # 503 / 429 before streaming starts; in a worker thread too (it asks Redis)
    slot = await run_in_threadpool(_start_answer, request)
    history = [turn.model_dump() for turn in body.history]
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    left = threading.Event()  # set when the client is gone

    def emit(event: dict | None) -> None:  # called from the worker thread: hands the event to the event loop
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def on_event(kind: str, data) -> None:
        if left.is_set():
            raise _Cancelled  # raised inside the pipeline's callback: it unwinds the pipeline and closes the LLM stream
        emit({"type": kind, **data} if kind == "sources" else {"type": kind, "text": data})

    def work() -> None:  # the pipeline is blocking code: it runs in a worker thread, the stream reads the queue
        try:
            with llm.deadline(config.ANSWER_DEADLINE_SECONDS):
                result = answer(body.q, body.k, student, history=history, on_event=on_event)
            _log_answer(True, "done", result)
            emit({"type": "done", "answer": result["answer"], "timing_s": result["timing_s"],
                  "trace_id": result["trace_id"], "student": where})
        except _Cancelled:
            _log_answer(True, "cancelled")  # nobody is listening any more
        except Exception as error:
            if down := _outage(error):
                _log_answer(True, "unavailable")
                emit({"type": "error", "message": down.detail})
            else:
                logs.log.exception("streamed answer failed")
                _log_answer(True, "failed")
                emit({"type": "error", "message": "The answer could not be finished."})
        finally:
            try:
                _answer_slots.give_back(slot)
            except Exception:  # Redis down: the slot runs out on its own (answer_slots.py), and the stream must end
                logs.log.exception("answer slot not given back")
            emit(None)  # end of stream

    loop.run_in_executor(None, work)

    async def lines():
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:  # the stream ended, or the client disconnected (the server then cancels this generator)
            left.set()

    return StreamingResponse(lines(), media_type="application/x-ndjson")


def _student(request: Request, store: ProfileStore, year: str | None, block: str | None, today: date | None,
             year_given_in: str | None = None):
    """(student context, where the student is), or 409 when the year must be asked first."""
    today = _date(today)
    if block and not config.TEST_OVERRIDES:
        raise HTTPException(403, "'block' is a test override; the server runs with TEST_OVERRIDES=0.")
    year, given_in = (year, year_given_in or academic_year(today)) if year else _saved(request, store)
    where = status(year, given_in, today, block or "")
    if where["ask_year"]:
        raise HTTPException(409, "Study year unknown or from an earlier academic year: save it with PUT /profile.")
    return student_context(year, today, block or ""), where


def _ask(q: str, request: Request, store: ProfileStore, k: int, year: str | None, block: str | None,
         today: date | None, history: list[dict], year_given_in: str | None = None) -> dict:
    student, where = _student(request, store, year, block, today, year_given_in)
    slot = _start_answer(request)
    try:
        with llm.deadline(config.ANSWER_DEADLINE_SECONDS):
            result = answer(q, k, student, history=history)
    except Exception as error:
        if down := _outage(error):  # the student may try again later
            _log_answer(False, "unavailable")
            raise down from error
        _log_answer(False, "failed")
        raise
    finally:
        _answer_slots.give_back(slot)
    _log_answer(False, "done", result)
    return result | {"student": where}  # AskOut picks the fields clients get


def _log_answer(streamed: bool, outcome: str, result: dict | None = None) -> None:
    """One "answer" log line and its metrics: how it ended and the time of each step (no question, answer or user)."""
    logs.write(event="answer", streamed=streamed, outcome=outcome, trace_id=result["trace_id"] if result else None,
               **({"timing_s": result["timing_s"]} if result else {}))
    metrics.answer(streamed, outcome, result["timing_s"] if result else None)
