"""How many questions the API answers: per user, per network address, and in total per day.

Every question costs 2-3 calls to the shared LLM server, and the API asks for no login (a study assistant should
not make students sign up or paste a key). So the limits use what a request already carries (api.py):
- the user: the browser's cookie id, the extension's id (both made and signed by the server, ids.py), or else the
  network address;
- the network address, with looser limits per minute and per day: a script that drops its id for every question
  still runs into them, and the address's daily limit is below the server's, so one address never uses up the day.
  An IPv6 address counts as its /64 network (address_key);
- the whole server per day: the shared LLM server never gets more than this budget, whoever asks.

Fixed windows: a key's count starts at its first question and starts again `seconds` later. Simple, at the cost of
up to twice the limit across the end of one window and the start of the next. The counts live in Redis, so that
several copies of the API behind a load balancer see the same counts.
"""

import ipaddress
import math
from dataclasses import dataclass

MINUTE = 60
DAY = 24 * 3600
# An IPv6 network is shared by one subscriber: providers give a home line or a phone a /64 or more (RIPE-690), and the
# device picks addresses inside it freely (privacy addresses, RFC 8981). So the limits count an IPv6 client per /64.
IPV6_NETWORK_BITS = 64


def address_key(host: str) -> str:
    """The key the per-address limits count for a client address: an IPv4 address as it is, an IPv6 address as its
    /64 network ("2001:db8:1:2::/64"), an IPv4 address seen through an IPv6 socket as the IPv4 address. Counted per
    single IPv6 address, a script could take a new one for every question. Anything else (a name) as it is."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    if ip.version == 4:
        return host
    if ip.ipv4_mapped:
        return str(ip.ipv4_mapped)
    network = int(ip) >> (128 - IPV6_NETWORK_BITS) << (128 - IPV6_NETWORK_BITS)
    return str(ipaddress.IPv6Network((network, IPV6_NETWORK_BITS)))


@dataclass(frozen=True)
class Refusal:
    retry_after: int  # seconds, for the Retry-After header
    message: str  # for the student


# Fixed windows in Redis, one key per window: its value is the hit count, and Redis deletes the key when the window
# ends (PEXPIRE, set at the first hit). The script checks every window first and counts the hit in all of them only
# when none is full, so a refused hit is counted nowhere. Redis runs a script as one step, with no other command in
# between: two API copies can never both take the last hit of a window. (INCR then EXPIRE as two separate commands
# could leave a key without expiry if the client failed in between; in the script both happen or neither.)
# KEYS: the window keys. ARGV: limit and length in milliseconds per window. Returns {0, 0} when counted, else
# {position of the first full window (from 1), milliseconds until it ends}.
TAKE_SCRIPT = """
for i, key in ipairs(KEYS) do
    if tonumber(redis.call('GET', key) or '0') >= tonumber(ARGV[2 * i - 1]) then
        local ttl = redis.call('PTTL', key)
        if ttl < 0 then ttl = tonumber(ARGV[2 * i]) end  -- no key yet (a limit of 0): a whole window
        return {i, ttl}
    end
end
for i, key in ipairs(KEYS) do
    if redis.call('INCR', key) == 1 then redis.call('PEXPIRE', key, ARGV[2 * i]) end
end
return {0, 0}
"""
KEY_PREFIX = "ragapp:limit:"


class RedisWindows:
    """take(): one hit in every window (key, limit, seconds), or in none. Shared by every client of the same Redis."""

    def __init__(self, client):
        self._take = client.register_script(TAKE_SCRIPT)

    def take(self, windows: list[tuple[str, int, float]]) -> tuple[int, float] | None:
        """None when counted, else (index of the first full window, seconds until it ends)."""
        keys = [KEY_PREFIX + key for key, _, _ in windows]
        args = [n for _, limit, seconds in windows for n in (limit, int(seconds * 1000))]
        position, wait_ms = self._take(keys=keys, args=args)
        return None if position == 0 else (position - 1, wait_ms / 1000)


class QuestionLimits:
    """The five limits a question must pass. take() counts it against all of them, or refuses it. A window's key names
    who it counts and its length, e.g. "ragapp:limit:question:user:60:<user id>"."""

    def __init__(self, client, user_per_minute: int, user_per_day: int, address_per_minute: int,
                 address_per_day: int, server_per_day: int):
        if address_per_day >= server_per_day:  # a client can collect several ids; its address is fixed
            raise ValueError(f"the daily limit per address ({address_per_day}) must be below the server's "
                             f"({server_per_day}): otherwise one address can use up every student's questions")
        # (limit, seconds, whose key, message). The messages follow common error-message guidance (NN/g, GOV.UK,
        # Microsoft): name the limit rather than judge the student, say when they can ask again, and apologise only
        # when the whole service is down for everyone (the server budget), which is not the student's doing.
        self._checks = [
            (user_per_minute, MINUTE, "user",
             "The limit is {limit} questions a minute. You can ask your next question in {wait}."),
            (user_per_day, DAY, "user",
             "The limit is {limit} questions a day. You can ask your next question in {wait}."),
            (address_per_minute, MINUTE, "address",
             "Your network has reached its limit of {limit} questions a minute. Please try again in {wait}."),
            (address_per_day, DAY, "address",
             "Your network has reached its limit of {limit} questions a day. Please try again in {wait}."),
            (server_per_day, DAY, "server",
             "Sorry, the assistant has answered all the questions it can today. It is available again in {wait}."),
        ]
        self._windows = RedisWindows(client)

    def take(self, user: str, address: str) -> Refusal | None:
        """None: the question is counted and may be answered. A Refusal: it is counted nowhere (so a refused
        question never uses up the address's or the server's share)."""
        keys = {"user": user, "address": address, "server": ""}
        refused = self._windows.take([(f"question:{whose}:{seconds}:{keys[whose]}", limit, seconds)
                                      for limit, seconds, whose, _ in self._checks])
        if not refused:
            return None
        check, wait = refused
        limit, _, _, message = self._checks[check]
        seconds = math.ceil(wait)
        return Refusal(seconds, message.format(limit=limit, wait=duration(seconds)))


class RateLimit:
    """At most `limit` hits per key in a window of `seconds`, under "ragapp:limit:<name>:<key>"."""

    def __init__(self, client, name: str, limit: int, seconds: float):
        self.name, self.limit, self.seconds = name, limit, seconds
        self._windows = RedisWindows(client)

    def take(self, key: str) -> int:
        """0 when the hit is counted, else the whole seconds to wait (and nothing is counted)."""
        refused = self._windows.take([(f"{self.name}:{key}", self.limit, self.seconds)])
        return math.ceil(refused[1]) if refused else 0


def duration(seconds: int) -> str:
    """45 -> '45 seconds', 600 -> '10 minutes', 86400 -> '24 hours' (rounded up: never sooner than it is)."""
    for size, unit in ((3600, "hour"), (60, "minute")):
        if seconds >= 2 * size:
            n = math.ceil(seconds / size)
            return f"{n} {unit}s"
    return f"{seconds} second" + ("" if seconds == 1 else "s")
