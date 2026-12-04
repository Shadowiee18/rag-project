"""Where the API keeps the state that several copies of it must share: the invite codes, the question limits, the
answer slots and the student profiles. All in the Redis at REDIS_URL, so any number of API copies behind a load
balancer count the same questions, share the answer slots and know the same students. The same Redis keeps the
query expansions the LLM already wrote (expansion_cache.py, turned on in api.py), for every copy to reuse.

Kept per process on purpose (copies may differ for a moment, at no real cost): the LLM circuit breaker (each copy
learns on its own that the LLM server is down, after at most 3 failed calls), the /health and block-page caches
(each refreshes within a minute) and the metrics (Prometheus reads every copy).
"""

from functools import lru_cache

import redis

from ragapp import config
from ragapp.answer_slots import AnswerSlots
from ragapp.invites import Invites
from ragapp.limits import QuestionLimits
from ragapp.profile_store import ProfileStore

TIMEOUT_SECONDS = 2  # a Redis that does not answer fails the request at once, instead of holding it


def connections() -> int:
    """Redis connections one copy of the API may open: one for each thread that can send a command at the same
    moment (a connection is held only during a command): every answer thread, every AnyIO thread (api.py) and the
    /health refresh thread. The event loop sends none (/metrics, which reads the day's count, runs in a thread).
    redis-py's own default, 100, would be a hidden cap once the answer slots grow: past it, a command fails at once
    (MaxConnectionsError) and the request gets 503 "unavailable", with Redis itself fine (seen in load test 2)."""
    answer_threads = config.MAX_CONCURRENT_ANSWERS
    anyio_threads = config.MAX_CONCURRENT_ANSWERS + config.OTHER_THREADS
    return answer_threads + anyio_threads + 1  # + the /health refresh thread


SLOT_MARGIN_SECONDS = 30  # a slot lasts the longest answer plus this, in case its copy never gives it back


def connect(url: str) -> redis.Redis:
    """A client for the Redis at `url` (it connects at its first command)."""
    if not url:
        raise RuntimeError("REDIS_URL is not set: the API keeps its limits, answer slots and profiles in Redis "
                           "(README, \"Running it\")")
    return redis.Redis.from_url(url, decode_responses=True, socket_timeout=TIMEOUT_SECONDS,
                                socket_connect_timeout=TIMEOUT_SECONDS, max_connections=connections())


@lru_cache(maxsize=1)
def client() -> redis.Redis:
    """This process's one client of the Redis at REDIS_URL (the API and its /health check share its connections)."""
    return connect(config.REDIS_URL)


def question_limits(client: redis.Redis) -> QuestionLimits:
    return QuestionLimits(client, config.USER_QUESTIONS_PER_MINUTE, config.USER_QUESTIONS_PER_DAY,
                          config.SERVER_QUESTIONS_PER_DAY)


def invites(client: redis.Redis) -> Invites:
    return Invites(client)


def answer_slots(client: redis.Redis) -> AnswerSlots:
    longest = config.ANSWER_DEADLINE_SECONDS + config.QUESTION_EMBED_TIMEOUT  # config.py, QUESTION_EMBED_TIMEOUT
    return AnswerSlots(client, config.MAX_CONCURRENT_ANSWERS, longest + SLOT_MARGIN_SECONDS,
                       per_student=config.STUDENT_CONCURRENT_ANSWERS)


def profiles(client: redis.Redis) -> ProfileStore:
    return ProfileStore(client)
