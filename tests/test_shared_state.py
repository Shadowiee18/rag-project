"""shared_state.py: the API keeps its invite codes, limits, answer slots and profiles in the Redis at REDIS_URL."""

import pytest

from ragapp import config, shared_state
from ragapp.limits import Counted


def test_without_redis_url_the_api_does_not_start():
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        shared_state.connect("")


def test_every_piece_of_state_is_kept_in_redis(redis_server):
    client = redis_server(decode_responses=True)
    assert shared_state.answer_slots(client).take("u1")
    assert isinstance(shared_state.question_limits(client).take("u1"), Counted)
    assert shared_state.invites(client).create(1)
    shared_state.profiles(client).save("u1", "Year2", "2026-27")
    kept = {key.split(":")[1] for key in client.keys("ragapp:*")}
    assert kept == {"answer_slots", "invite", "limit", "profile"}


def test_a_slot_outlasts_the_longest_answer(redis_server):
    """A slow answer keeps its slot until it is done; only a slot nobody gives back runs out. The longest answer: the
    deadline, plus embedding the question if that starts just before the deadline (its own timeout bounds it)."""
    longest = config.ANSWER_DEADLINE_SECONDS + config.QUESTION_EMBED_TIMEOUT
    assert shared_state.answer_slots(redis_server()).seconds > longest


def test_the_redis_client_reads_text_and_does_not_wait_long():
    settings = shared_state.connect("redis://localhost:6379/0").connection_pool.connection_kwargs
    assert settings["decode_responses"] is True  # profiles come back as text
    assert settings["socket_timeout"] == settings["socket_connect_timeout"] == shared_state.TIMEOUT_SECONDS


def test_every_thread_that_can_use_redis_at_once_has_a_connection(monkeypatch):
    """The answer threads, AnyIO's threads, the /health refresh and the event loop (api.py): never fewer connections
    than those, however many answer slots the LLM capacity gives (redis-py's default of 100 was a hidden cap)."""
    import ragapp.api as api

    threads = api.ANSWER_THREADS._max_workers + config.MAX_CONCURRENT_ANSWERS + config.OTHER_THREADS + 2
    assert shared_state.connect("redis://localhost:6379/0").connection_pool.max_connections == threads
    monkeypatch.setattr(config, "MAX_CONCURRENT_ANSWERS", 129)  # 96,000 LLM calls a day
    assert shared_state.connect("redis://localhost:6379/0").connection_pool.max_connections == 129 * 2 + 40 + 2
