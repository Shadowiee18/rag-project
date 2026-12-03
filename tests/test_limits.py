"""Question limits (limits.py), with a fake clock instead of waiting."""

import fakeredis
import pytest

from ragapp.limits import DAY, QuestionLimits, RateLimit, RedisQuestionLimits, RedisRateLimit, address_key


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_key_gets_its_limit_then_waits_until_its_window_ends():
    clock = Clock()
    limit = RateLimit(2, 60, clock)
    for _ in range(2):
        assert limit.wait("a") == 0
        limit.add("a")
    clock.now += 15
    assert limit.wait("a") == 45  # the window started at the first hit
    clock.now += 45
    assert limit.wait("a") == 0  # a new window


def test_keys_are_counted_apart():
    limit = RateLimit(1, 60, Clock())
    limit.add("a")
    assert limit.wait("a") > 0
    assert limit.wait("b") == 0


def test_keys_of_ended_windows_are_forgotten_when_many_are_kept(monkeypatch):
    monkeypatch.setattr("ragapp.limits.MAX_KEYS", 3)
    clock = Clock()
    limit = RateLimit(1, 60, clock)
    for key in "abc":
        limit.add(key)
    clock.now += 60
    limit.add("d")  # the 4th key: a, b and c have ended, so they go
    assert set(limit._windows) == {"d"}


def limits(clock, user_minute=2, user_day=5, address_minute=4, address_day=8, server_day=10):
    return QuestionLimits(user_minute, user_day, address_minute, address_day, server_day, clock)


def test_a_user_past_the_minute_limit_is_told_when_to_try_again():
    clock = Clock()
    lim = limits(clock)
    assert lim.take("u1", "1.2.3.4") is None
    assert lim.take("u1", "1.2.3.4") is None
    clock.now += 20
    refusal = lim.take("u1", "1.2.3.4")
    assert refusal.retry_after == 40
    assert refusal.message == "The limit is 2 questions a minute. You can ask your next question in 40 seconds."
    assert lim.take("u2", "1.2.3.4") is None  # another user on the same network still gets an answer


def test_the_daily_user_limit_says_hours():
    clock = Clock()
    lim = limits(clock, user_minute=100, user_day=1)
    lim.take("u1", "a")
    refusal = lim.take("u1", "a")
    assert refusal.retry_after == DAY
    assert "24 hours" in refusal.message


def test_the_address_limit_catches_a_client_that_changes_its_id_every_question():
    lim = limits(Clock(), address_minute=3)
    assert [lim.take(f"new-id-{i}", "1.2.3.4") is None for i in range(4)] == [True, True, True, False]


def test_one_address_cannot_use_up_the_server_budget_even_with_a_new_id_every_question():
    """User ids are the client's choice, so only the address holds a script back: its daily limit is below the
    server's, and the questions left over stay for everyone else."""
    lim = limits(Clock(), user_minute=100, user_day=100, address_minute=100, address_day=6, server_day=10)
    answered = [lim.take(f"new-id-{i}", "1.2.3.4") is None for i in range(8)]
    assert answered == [True] * 6 + [False] * 2
    assert lim.take("new-id-9", "1.2.3.4").message.startswith("Your network has reached its limit of 6 questions a day")
    assert lim.take("a-student", "10.0.0.1") is None  # the server still has questions for another network


def test_an_address_limit_as_large_as_the_server_budget_is_refused_at_start():
    with pytest.raises(ValueError, match="below the server"):
        limits(Clock(), address_day=10, server_day=10)


def test_the_server_budget_holds_whoever_asks():
    lim = limits(Clock(), address_day=2, server_day=3)
    answered = [lim.take(f"u{i}", f"10.0.0.{i}") is None for i in range(5)]
    assert answered == [True, True, True, False, False]
    assert "today" in lim.take("someone", "10.9.9.9").message


def test_a_refused_question_is_counted_nowhere():
    """Refused by the user's limit: it must not use up the address's or the server's questions."""
    lim = limits(Clock(), user_minute=1, address_minute=2, address_day=2, server_day=3)
    lim.take("u1", "a")
    for _ in range(5):
        assert lim.take("u1", "a") is not None
    assert lim.take("u2", "a") is None  # the address and the server still had one question left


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


# The same limits in Redis (RedisQuestionLimits, RedisRateLimit): two clients on one fake Redis server stand for two
# copies of the API behind a load balancer.

@pytest.fixture
def two_copies():
    server = fakeredis.FakeServer()
    return fakeredis.FakeRedis(server=server), fakeredis.FakeRedis(server=server)


def test_two_api_copies_share_the_question_limits(two_copies):
    first, second = (RedisQuestionLimits(client, 2, 5, 4, 8, 10) for client in two_copies)
    assert first.take("u1", "1.2.3.4") is None
    assert second.take("u1", "1.2.3.4") is None
    refusal = first.take("u1", "1.2.3.4")  # the third question a minute, whichever copy answers it
    assert refusal.retry_after == 60
    assert refusal.message == "The limit is 2 questions a minute. You can ask your next question in 60 seconds."
    assert second.take("u2", "1.2.3.4") is None


def test_a_refused_question_is_counted_nowhere_in_redis(two_copies):
    first, second = (RedisQuestionLimits(client, 1, 100, 2, 2, 3) for client in two_copies)
    first.take("u1", "a")
    for _ in range(5):
        assert second.take("u1", "a") is not None
    assert first.take("u2", "a") is None  # the address and the server still had one question left


def test_every_redis_window_ends_by_itself(two_copies):
    """Each count is a key that Redis deletes when its window ends: none stays forever (no clean-up needed)."""
    client, _ = two_copies
    RedisQuestionLimits(client, 2, 5, 4, 8, 10).take("u1", "1.2.3.4")
    ttls = {key.decode(): client.pttl(key) for key in client.keys("*")}
    assert len(ttls) == 5
    assert all(0 < ttl <= (DAY if ":86400:" in key else 60) * 1000 for key, ttl in ttls.items())


def test_a_limit_of_zero_refuses_for_a_whole_window_in_redis(two_copies):
    refusal = RedisQuestionLimits(two_copies[0], 0, 5, 4, 8, 10).take("u1", "1.2.3.4")
    assert refusal.retry_after == 60


def test_two_api_copies_share_the_new_id_limit(two_copies):
    first, second = (RedisRateLimit(client, "new_ids", 2, 60) for client in two_copies)
    assert first.take("1.2.3.4") == 0
    assert second.take("1.2.3.4") == 0
    assert first.take("1.2.3.4") == 60
    assert second.take("5.6.7.8") == 0
