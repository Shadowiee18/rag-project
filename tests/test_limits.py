"""Question limits (limits.py), on a Redis: fakeredis, or a real one with TEST_REDIS_URL (redis_server, conftest.py)."""

import pytest

from ragapp.limits import DAY, QuestionLimits, RateLimit, address_key


@pytest.fixture
def two_copies(redis_server):
    """Two clients on one Redis server stand for two copies of the API behind a load balancer."""
    return redis_server(), redis_server()


def limits(client, user_minute=2, user_day=5, address_minute=4, address_day=8, server_day=10):
    return QuestionLimits(client, user_minute, user_day, address_minute, address_day, server_day)


def test_a_user_past_the_minute_limit_is_told_when_to_try_again(two_copies):
    first, second = (limits(client) for client in two_copies)
    assert first.take("u1", "1.2.3.4") is None
    assert second.take("u1", "1.2.3.4") is None
    refusal = first.take("u1", "1.2.3.4")  # the third question a minute, whichever copy answers it
    assert refusal.retry_after == 60
    assert refusal.message == "The limit is 2 questions a minute. You can ask your next question in 60 seconds."
    assert second.take("u2", "1.2.3.4") is None  # another user on the same network still gets an answer


def test_the_daily_user_limit_says_hours(redis_server):
    lim = limits(redis_server(), user_minute=100, user_day=1)
    lim.take("u1", "a")
    refusal = lim.take("u1", "a")
    assert refusal.retry_after == DAY
    assert "24 hours" in refusal.message


def test_the_address_limit_catches_a_client_that_changes_its_id_every_question(redis_server):
    lim = limits(redis_server(), address_minute=3)
    assert [lim.take(f"new-id-{i}", "1.2.3.4") is None for i in range(4)] == [True, True, True, False]


def test_one_address_cannot_use_up_the_server_budget_even_with_a_new_id_every_question(redis_server):
    """User ids are the client's choice, so only the address holds a script back: its daily limit is below the
    server's, and the questions left over stay for everyone else."""
    lim = limits(redis_server(), user_minute=100, user_day=100, address_minute=100, address_day=6, server_day=10)
    answered = [lim.take(f"new-id-{i}", "1.2.3.4") is None for i in range(8)]
    assert answered == [True] * 6 + [False] * 2
    assert lim.take("new-id-9", "1.2.3.4").message.startswith("Your network has reached its limit of 6 questions a day")
    assert lim.take("a-student", "10.0.0.1") is None  # the server still has questions for another network


def test_an_address_limit_as_large_as_the_server_budget_is_refused_at_start(redis_server):
    with pytest.raises(ValueError, match="below the server"):
        limits(redis_server(), address_day=10, server_day=10)


def test_the_server_budget_holds_whoever_asks(redis_server):
    lim = limits(redis_server(), address_day=2, server_day=3)
    answered = [lim.take(f"u{i}", f"10.0.0.{i}") is None for i in range(5)]
    assert answered == [True, True, True, False, False]
    assert "today" in lim.take("someone", "10.9.9.9").message


def test_a_refused_question_is_counted_nowhere(two_copies):
    """Refused by the user's limit: it must not use up the address's or the server's questions."""
    first, second = (limits(client, user_minute=1, address_minute=2, address_day=2, server_day=3)
                     for client in two_copies)
    first.take("u1", "a")
    for _ in range(5):
        assert second.take("u1", "a") is not None
    assert first.take("u2", "a") is None  # the address and the server still had one question left


def test_every_window_ends_by_itself(redis_server):
    """Each count is a key that Redis deletes when its window ends: none stays forever (no clean-up needed)."""
    client = redis_server()
    limits(client).take("u1", "1.2.3.4")
    ttls = {key.decode(): client.pttl(key) for key in client.keys("*")}
    assert len(ttls) == 5
    assert all(0 < ttl <= (DAY if ":86400:" in key else 60) * 1000 for key, ttl in ttls.items())


def test_a_limit_of_zero_refuses_for_a_whole_window(redis_server):
    assert limits(redis_server(), user_minute=0).take("u1", "1.2.3.4").retry_after == 60


def test_two_api_copies_share_the_new_id_limit(two_copies):
    first, second = (RateLimit(client, "new_ids", 2, 60) for client in two_copies)
    assert first.take("1.2.3.4") == 0
    assert second.take("1.2.3.4") == 0
    assert first.take("1.2.3.4") == 60
    assert second.take("5.6.7.8") == 0


@pytest.mark.parametrize("host, key", [
    ("203.0.113.7", "203.0.113.7"),  # IPv4: one address is one key
    ("2001:db8:1:2:aaaa:bbbb:cccc:dddd", "2001:db8:1:2::/64"),
    ("2001:db8:1:2::1", "2001:db8:1:2::/64"),  # the same /64 network: the same key
    ("2001:db8:1:3::1", "2001:db8:1:3::/64"),  # the next network: its own key
    ("::ffff:203.0.113.7", "203.0.113.7"),  # an IPv4 client seen through an IPv6 socket
    ("testclient", "testclient"),  # not an IP address: as it is
])
def test_ipv6_addresses_count_per_64_network(host, key):
    """One IPv6 home line or phone gets a whole /64 network (2^64 addresses): counted per address, a script could
    take a new one for every question."""
    assert address_key(host) == key
