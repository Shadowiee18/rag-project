"""Question limits (limits.py), on a Redis: fakeredis, or a real one with TEST_REDIS_URL (redis_server, conftest.py)."""

import pytest

from ragapp.limits import DAY, QuestionLimits


@pytest.fixture
def two_copies(redis_server):
    """Two clients on one Redis server stand for two copies of the API behind a load balancer."""
    return redis_server(), redis_server()


def limits(client, user_minute=2, user_day=5, server_day=10):
    return QuestionLimits(client, user_minute, user_day, server_day)


def test_a_user_past_the_minute_limit_is_told_when_to_try_again(two_copies):
    first, second = (limits(client) for client in two_copies)
    assert first.take("u1") is None
    assert second.take("u1") is None
    refusal = first.take("u1")  # the third question a minute, whichever copy answers it
    assert refusal.retry_after == 60
    assert refusal.message == "The limit is 2 questions a minute. You can ask your next question in 60 seconds."
    assert second.take("u2") is None  # another student still gets an answer


def test_the_daily_user_limit_says_hours(redis_server):
    lim = limits(redis_server(), user_minute=100, user_day=1)
    lim.take("u1")
    refusal = lim.take("u1")
    assert refusal.retry_after == DAY
    assert "24 hours" in refusal.message


def test_a_student_limit_as_large_as_the_server_budget_is_refused_at_start(redis_server):
    """One code must never use up the day for every student."""
    with pytest.raises(ValueError, match="below the server"):
        limits(redis_server(), user_day=10, server_day=10)


def test_the_server_budget_holds_whoever_asks(redis_server):
    lim = limits(redis_server(), user_day=2, server_day=3)
    answered = [lim.take(f"u{i}") is None for i in range(5)]
    assert answered == [True, True, True, False, False]
    assert "today" in lim.take("someone").message


def test_a_refused_question_is_counted_nowhere(two_copies):
    """Refused by the student's limit: it must not use up the server's questions."""
    first, second = (limits(client, user_minute=1, user_day=1, server_day=2) for client in two_copies)
    first.take("u1")
    for _ in range(5):
        assert second.take("u1") is not None
    assert first.take("u2") is None  # the server still had one question left


def test_every_window_ends_by_itself(redis_server):
    """Each count is a key that Redis deletes when its window ends: none stays forever (no clean-up needed)."""
    client = redis_server()
    limits(client).take("u1")
    ttls = {key.decode(): client.pttl(key) for key in client.keys("*")}
    assert len(ttls) == 3
    assert all(0 < ttl <= (DAY if ":86400:" in key else 60) * 1000 for key, ttl in ttls.items())


def test_a_limit_of_zero_refuses_for_a_whole_window(redis_server):
    assert limits(redis_server(), user_minute=0).take("u1").retry_after == 60


def test_the_default_limits_let_ten_students_use_their_whole_day():
    """The sizing rule (loadtest/README.md): a student's day is one long study session, and the server's budget holds
    at least ten such days, so one or a few heavy users never use up the day for everyone else."""
    from ragapp import config

    assert config.USER_QUESTIONS_PER_DAY >= 30
    assert config.SERVER_QUESTIONS_PER_DAY // config.USER_QUESTIONS_PER_DAY >= 10
