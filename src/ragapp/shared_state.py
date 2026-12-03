"""Where the API keeps the state that several copies of it must share: the question limits, the new-id limit, the
answer slots and the student profiles.

Without REDIS_URL each API process keeps its own (in memory, profiles in the SQLite file): one process is the whole
server. With REDIS_URL they all live in that Redis, so any number of API copies behind a load balancer count the same
questions, share the answer slots and know the same students. Each function gives the one or the other; both have
the same methods.

Kept per process on purpose (copies may differ for a moment, at no real cost): the LLM circuit breaker (each copy
learns on its own that the LLM server is down, after at most 3 failed calls), the /health and block-page caches
(each refreshes within a minute) and the metrics (Prometheus reads every copy).
"""

import redis

from ragapp import config
from ragapp.answer_slots import AnswerSlots, MemorySlots, RedisSlots
from ragapp.limits import MINUTE, QuestionLimits, RateLimit, RedisQuestionLimits, RedisRateLimit
from ragapp.profile_store import Profiles, ProfileStore, RedisProfileStore

TIMEOUT_SECONDS = 2  # a Redis that does not answer fails the request at once, instead of holding it
SLOT_MARGIN_SECONDS = 30  # a Redis slot lasts the answer deadline plus this, in case its copy never gives it back


def connect(url: str) -> redis.Redis | None:
    """A client for the Redis at `url` (it connects at its first command), or None without one."""
    if not url:
        return None
    return redis.Redis.from_url(url, decode_responses=True, socket_timeout=TIMEOUT_SECONDS,
                                socket_connect_timeout=TIMEOUT_SECONDS)


def question_limits(client: redis.Redis | None) -> QuestionLimits:
    limits = (config.USER_QUESTIONS_PER_MINUTE, config.USER_QUESTIONS_PER_DAY, config.ADDRESS_QUESTIONS_PER_MINUTE,
              config.ADDRESS_QUESTIONS_PER_DAY, config.SERVER_QUESTIONS_PER_DAY)
    return RedisQuestionLimits(client, *limits) if client is not None else QuestionLimits(*limits)


def new_id_limit(client: redis.Redis | None) -> RateLimit | RedisRateLimit:
    limit = config.NEW_IDS_PER_ADDRESS_PER_MINUTE
    return RedisRateLimit(client, "new_ids", limit, MINUTE) if client is not None else RateLimit(limit, MINUTE)


def answer_slots(client: redis.Redis | None) -> AnswerSlots:
    if client is not None:
        return RedisSlots(client, config.MAX_CONCURRENT_ANSWERS, config.ANSWER_DEADLINE_SECONDS + SLOT_MARGIN_SECONDS)
    return MemorySlots(config.MAX_CONCURRENT_ANSWERS)


def profiles(client: redis.Redis | None) -> Profiles:
    return RedisProfileStore(client) if client is not None else ProfileStore(config.PROFILE_DB)
