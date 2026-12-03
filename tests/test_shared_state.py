"""shared_state.py: REDIS_URL decides where the API keeps its limits, answer slots and profiles."""

import fakeredis

from ragapp import config, shared_state
from ragapp.answer_slots import MemorySlots
from ragapp.limits import QuestionLimits, RateLimit
from ragapp.profile_store import ProfileStore


def test_without_redis_each_process_keeps_its_own_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROFILE_DB", tmp_path / "p.sqlite3")
    assert shared_state.connect("") is None
    assert type(shared_state.question_limits(None)) is QuestionLimits
    assert type(shared_state.new_id_limit(None)) is RateLimit
    assert type(shared_state.answer_slots(None)) is MemorySlots
    assert type(shared_state.profiles(None)) is ProfileStore


def test_with_redis_every_piece_of_state_is_kept_there():
    client = fakeredis.FakeRedis(decode_responses=True)
    assert shared_state.answer_slots(client).take()
    assert shared_state.question_limits(client).take("u1", "1.2.3.4") is None
    assert shared_state.new_id_limit(client).take("1.2.3.4") == 0
    shared_state.profiles(client).save("u1", "Year2", "2026-27")
    kept = {key.split(":")[1] for key in client.keys("ragapp:*")}
    assert kept == {"answer_slots", "limit", "profile"}
    assert any(key.startswith("ragapp:limit:new_ids:") for key in client.keys("ragapp:limit:*"))


def test_a_redis_slot_outlasts_the_answer_deadline():
    """A slow answer keeps its slot until it is done; only a slot nobody gives back runs out."""
    assert shared_state.answer_slots(fakeredis.FakeRedis()).seconds > config.ANSWER_DEADLINE_SECONDS


def test_the_redis_client_reads_text_and_does_not_wait_long():
    settings = shared_state.connect("redis://localhost:6379/0").connection_pool.connection_kwargs
    assert settings["decode_responses"] is True  # profiles come back as text
    assert settings["socket_timeout"] == settings["socket_connect_timeout"] == shared_state.TIMEOUT_SECONDS
