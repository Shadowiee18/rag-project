"""HTTP API for the RAG system.

Run:  uv run uvicorn ragapp.api:app --reload    then open http://127.0.0.1:8000 (chat), or /docs (the API) with API_DOCS=1

Only students with an invite code (invites.py) can use it. The chat page sends the code once (POST /invite-code) and
then keeps it in a cookie; the browser extension sends it as the X-Invite-Code header. Without a valid code, every
request about a student (/profile, /ask) gets 401. The code's hash is the student's id for the question limits and the
saved year (profile_store.py); the block and week come from today's date.

Follow-up questions: POST /ask sends the earlier turns of the chat along with the question. The server keeps no
chat state, so any server instance can answer any request; the chat page holds the conversation.
POST /ask/stream takes the same body and sends the answer while it is written (one JSON object per line).
"""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from anyio import to_thread
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest
from pydantic import BaseModel, Field
import redis

from ragapp import clock, config, invites, llm, logs, metrics, profile_store, rewrite, shared_state
from ragapp.answer_slots import Full, Slot
from ragapp.bm25 import load_bm25
from ragapp.colbert import load_colbert
from ragapp.expansion_cache import ExpansionCache
from ragapp.health import calendar_days_left, health as check_health
from ragapp.limits import Counted, Refusal, duration
from ragapp.outage import server_problem
from ragapp.profile import academic_year, status, student_context
from ragapp.profile_store import ProfileStore
from ragapp.rag import answer
from ragapp.security_headers import SecurityHeaders, page_policy
from ragapp.tracing import setup as setup_tracing
from ragapp.watchdog import Watchdog

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs before the API takes its first request: load the keyword (BM25) and reranker (ColBERT) models now, not
    on the first question. That question no longer waits for them, two first questions at once can't each load them,
    and missing model files stop the start with an error instead of failing a student's question. Then turn on the
    query-expansion cache (expansion_cache.py) until the API stops, and the watchdog: a copy whose event loop is
    stuck for a minute ends itself, and Docker starts it again (watchdog.py). And AnyIO's threads: room for every
    answer slot and the short requests (config.OTHER_THREADS)."""
    to_thread.current_default_thread_limiter().total_tokens = config.MAX_CONCURRENT_ANSWERS + config.OTHER_THREADS
    load_bm25()
    load_colbert()
    # A repeated question reuses its query expansion from Redis: one call less to the shared LLM server
    rewrite.cache = ExpansionCache(_redis, config.LLM_MODEL, rewrite.EXPAND_PROMPT)
    watchdog = Watchdog()
    heartbeat = watchdog.start()
    yield
    watchdog.stop()
    heartbeat.cancel()
    rewrite.cache = None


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

COOKIE = "ragapp_code"  # the chat page's invite code (POST /invite-code sets it)
CODE_HEADER = "X-Invite-Code"  # the browser extension's invite code (it gets no cookie)

Year = Literal["Year1", "Year2", "Year3"]
Block = Literal["BlockA", "BlockB", "BlockC", "BlockD", "Semester1", "Semester2"]

# The state several copies of the API share, in Redis (shared_state.py)
_redis = shared_state.client()
# Answers in progress (config.MAX_CONCURRENT_ANSWERS, answer_slots.py). A question that finds no free slot gets 503;
# one from a student who already holds their share (config.STUDENT_CONCURRENT_ANSWERS) gets 429.
_answer_slots = shared_state.answer_slots(_redis)
_limits = shared_state.question_limits(_redis)
# Threads. The pipeline is blocking code, so an answer holds a thread for all its seconds. The answer slots are shared
# by every copy, so one copy may hold all of them (the other restarting, or the round robin landing that way); with
# fewer threads than slots, an answer that took a slot would wait for a thread while holding it, and the copy would
# answer fewer at once than the slots allow, with no error anywhere. Python's defaults are such hidden caps:
# asyncio's default executor has min(32, CPUs + 4) threads (6 on a 2-CPU server), AnyIO's pool (sync routes and
# run_in_threadpool) 40. So both are sized from the slots:
# - a streamed answer runs in a pool of its own, one thread per slot;
ANSWER_THREADS = ThreadPoolExecutor(max_workers=config.MAX_CONCURRENT_ANSWERS, thread_name_prefix="answer")
# - AnyIO's pool (set in lifespan, per event loop) has one per slot, for sync POST /ask, which answers in its thread,
#   plus config.OTHER_THREADS (AnyIO's own default, 40) for everything else: requests that read Redis for
#   milliseconds (profile, invite code, the checks before a stream), so a copy busy with every slot still answers
#   those. Redis's connection pool has room for all of these threads (shared_state.py).
_invites = shared_state.invites(_redis)
# Read at each scrape of /metrics, for the alerts (metrics.State; infra/prometheus/alerts.yml)
REGISTRY.register(metrics.State(lambda: _limits.server_questions(), config.SERVER_QUESTIONS_PER_DAY,
                                lambda: llm.breaker.retry_after() > 0, calendar_days_left))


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


def _take_slot(user: str) -> Slot:
    slot = _answer_slots.take(user)
    if slot is Full.ALL:
        raise _unavailable(5, "busy")
    if slot is Full.STUDENT:  # about this student, not the server: 429, as the other limits of one student
        metrics.refusal(429, "answers_at_once")
        raise HTTPException(429, _at_once_message(_answer_slots.per_student), headers={"Retry-After": "5"})
    return slot


def _at_once_message(limit: int) -> str:
    """As the question limits' messages (limits.py): name the limit, then say when the student can ask again."""
    if limit == 1:
        return ("The limit is 1 question at a time. You can ask your next question when the answer to your last one "
                "is finished.")
    return (f"The limit is {limit} questions at a time. You can ask your next question when one of your answers is "
            "finished.")


def _start_answer(user: str) -> tuple[Slot, Counted]:
    """503 at once while the LLM server is known to be down (llm.breaker); else take an answer slot (503 when none
    is free, 429 when the student already holds their share), then count the question against the limits (429, and
    the slot goes back). These refusals come before the question is counted, so they cost the student nothing.
    Returns the slot, to give back when done, and the counted question, to give back if a service fails during the
    answer (_give_question_back): the retry a 503 asks for is then free too. Only a copy that crashes mid-answer
    keeps the question counted, as do a bug (500) and a student who leaves the stream."""
    if wait := llm.breaker.retry_after():
        raise _unavailable(wait, "llm_down")
    slot = _take_slot(user)
    try:
        counted = _limits.take(user)
    except Exception:  # Redis down (503, _shared_state_down): the slot goes back, or runs out if Redis is gone
        _give_slot_back(slot)
        raise
    if isinstance(counted, Refusal):
        _give_slot_back(slot)
        metrics.refusal(429, "question_limit")
        raise HTTPException(429, counted.message, headers={"Retry-After": str(counted.retry_after)})
    return slot, counted


def _give_slot_back(slot: Slot) -> None:
    """Never raises: when Redis fails here the slot runs out on its own (answer_slots.py), and whatever the request
    was about to send (an answer, a 503 or a 429) is still sent."""
    try:
        _answer_slots.give_back(slot)
    except Exception:
        logs.log.exception("answer slot not given back")


def _give_question_back(counted: Counted) -> None:
    """The answer failed because a service was down: the question no longer counts (limits.py). Never raises: when
    Redis fails here too, the student still gets the 503 that says when to try again (the question then stays
    counted)."""
    try:
        _limits.give_back(counted)
    except Exception:
        logs.log.exception("question not given back")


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


def _student_id(request: Request) -> str:
    """The student's id from their invite code (the chat page's cookie, else the extension's header), or 401."""
    if user := _invites.user(request.cookies.get(COOKIE) or request.headers.get(CODE_HEADER)):
        return user
    raise _no_code("Enter your invite code to use the study assistant.")


def _no_code(message: str) -> HTTPException:
    metrics.refusal(401, "invite_code")
    # RFC 9110: a 401 says how to authenticate, in WWW-Authenticate (here: send an invite code)
    return HTTPException(401, message, headers={"WWW-Authenticate": "InviteCode"})


def _saved(user: str, store: ProfileStore) -> tuple[str, str]:
    """(year, academic year it was given in) from the saved profile; ("", "") without one."""
    saved = store.get(user)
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
def metrics_page():
    """Counts and timings in Prometheus' text format, for a Prometheus server to scrape (metrics.py). No user content.
    (A route, not app.mount(make_asgi_app()): a mount answers only /metrics/ and redirects /metrics to it.)
    A plain def, so it runs in a worker thread: a scrape reads the day's count from Redis, which blocks (up to its
    timeouts and redis-py's retries when Redis hangs), and on the event loop it would stall every stream of the copy."""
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
    return status(*_saved(_student_id(request), store), _date(today))


class ProfileIn(BaseModel):
    year: Year


@app.put("/profile")
def put_profile(body: ProfileIn, request: Request, response: Response, store: Store, today: date | None = None):
    """Save the study year for the current academic year. today: test override (TEST_OVERRIDES=1)."""
    today = _date(today)
    store.save(_student_id(request), body.year, academic_year(today))
    return status(body.year, academic_year(today), today)


@app.delete("/profile", status_code=204)
def delete_profile(request: Request, store: Store):
    """Forget me: delete the saved study year. The invite code stays (the student still has it), and so do the question
    limits' counters until they expire (within a day): deleting them would hand out their questions again."""
    store.delete(_student_id(request))


class CodeIn(BaseModel):
    code: str = Field(max_length=100)


@app.post("/invite-code", status_code=204)
def invite_code(body: CodeIn, request: Request, response: Response):
    """The chat page's way in: a valid code is kept in a cookie, which the browser then sends with every request
    (the extension sends the code itself, as X-Invite-Code). 401 for a code that was not made or was revoked."""
    if not _invites.user(body.code):
        raise _no_code("That invite code is not valid. Check it and try again.")
    response.set_cookie(COOKIE, invites.normalise(body.code), max_age=profile_store.DAYS * 24 * 3600,
                        **_cookie_options(request))


@app.post("/sign-out", status_code=204)
def sign_out(request: Request, response: Response):
    """Sign out on this device: the browser deletes the invite-code cookie (the page's script cannot, it is HttpOnly),
    so the next person on a shared computer is asked for a code. The code stays valid, for the student's other devices
    and to sign in again, and so does the saved year. Needs no valid code: clearing the cookie is always allowed."""
    response.delete_cookie(COOKIE, **_cookie_options(request))


def _cookie_options(request: Request) -> dict:
    """The cookie's attributes; deleting it sends the same ones. Secure only over https (from the trusted proxy:
    uvicorn's FORWARDED_ALLOW_IPS), else a browser on plain http://localhost would not keep it."""
    return {"httponly": True, "samesite": "lax", "secure": request.url.scheme == "https"}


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
    401 without a valid invite code (cookie or X-Invite-Code).
    409 when the year must be asked first (none saved, or saved in an earlier academic year).
    503 when MAX_CONCURRENT_ANSWERS questions are already being answered, while the LLM server is known to be down,
    when a service the answer needs fails, or when the answer is not done within ANSWER_DEADLINE_SECONDS. A 503
    never costs a question: the last three give it back.
    429 past a question limit (limits.py), or while the student's own earlier answers still run
    (STUDENT_CONCURRENT_ANSWERS), with Retry-After and a message saying when to try again."""
    history = [turn.model_dump() for turn in body.history]
    return _ask(body.q, request, store, body.k, body.year, body.block, body.today, history, body.year_given_in)


@app.post("/ask/stream")
async def ask_stream(body: AskIn, request: Request, store: Store):
    """As POST /ask, but the answer arrives while it is written: application/x-ndjson, one JSON object per line:
    {"type": "sources", "standalone_question", "sources"} when the passages are chosen, then {"type": "token",
    "text"} pieces, then {"type": "done", "answer", "timing_s", "trace_id", "student"} (or {"type": "error"}).
    If the client leaves, the answer stops at its next piece: the model's stream is closed, no more LLM work."""
    # 401/409/403 before streaming starts. These read the code and the profile from Redis, which blocks: in a worker
    # thread, so the event loop keeps serving every other request meanwhile.
    user = await run_in_threadpool(_student_id, request)
    student, where = await run_in_threadpool(_student, user, store, body.year, body.block, body.today,
                                             body.year_given_in)
    # 503 / 429 before streaming starts; in a worker thread too (it asks Redis)
    slot, counted = await run_in_threadpool(_start_answer, user)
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
                _give_question_back(counted)  # before the error event: a retry at once finds it given back
                _log_answer(True, "unavailable")
                emit({"type": "error", "message": down.detail})
            else:
                logs.log.exception("streamed answer failed")
                _log_answer(True, "failed")
                emit({"type": "error", "message": "The answer could not be finished."})
        finally:
            _give_slot_back(slot)  # never raises: the stream must end
            emit(None)  # end of stream

    loop.run_in_executor(ANSWER_THREADS, work)

    async def lines():
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:  # the stream ended, or the client disconnected (the server then cancels this generator)
            left.set()

    return StreamingResponse(lines(), media_type="application/x-ndjson")


def _student(user: str, store: ProfileStore, year: str | None, block: str | None, today: date | None,
             year_given_in: str | None = None):
    """(student context, where the student is), or 409 when the year must be asked first."""
    today = _date(today)
    if block and not config.TEST_OVERRIDES:
        raise HTTPException(403, "'block' is a test override; the server runs with TEST_OVERRIDES=0.")
    year, given_in = (year, year_given_in or academic_year(today)) if year else _saved(user, store)
    where = status(year, given_in, today, block or "")
    if where["ask_year"]:
        raise HTTPException(409, "Study year unknown or from an earlier academic year: save it with PUT /profile.")
    return student_context(year, today, block or ""), where


def _ask(q: str, request: Request, store: ProfileStore, k: int, year: str | None, block: str | None,
         today: date | None, history: list[dict], year_given_in: str | None = None) -> dict:
    user = _student_id(request)
    student, where = _student(user, store, year, block, today, year_given_in)
    slot, counted = _start_answer(user)
    try:
        with llm.deadline(config.ANSWER_DEADLINE_SECONDS):
            result = answer(q, k, student, history=history)
    except Exception as error:
        if down := _outage(error):  # the student may try again later, and that retry is free
            _give_question_back(counted)
            _log_answer(False, "unavailable")
            raise down from error
        _log_answer(False, "failed")
        raise
    finally:
        _give_slot_back(slot)  # never raises: a finished answer is still sent
    _log_answer(False, "done", result)
    return result | {"student": where}  # AskOut picks the fields clients get


def _log_answer(streamed: bool, outcome: str, result: dict | None = None) -> None:
    """One "answer" log line and its metrics: how it ended and the time of each step (no question, answer or user)."""
    logs.write(event="answer", streamed=streamed, outcome=outcome, trace_id=result["trace_id"] if result else None,
               **({"timing_s": result["timing_s"]} if result else {}))
    metrics.answer(streamed, outcome, result["timing_s"] if result else None)
