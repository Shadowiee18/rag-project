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
up to twice the limit across the end of one window and the start of the next. The counts live in this process's
memory, as the answer slots in api.py do: one API process is one server. Several copies of the API behind a load
balancer would keep them in a shared store (Redis), so every copy sees the same counts.
"""

import ipaddress
import math
import threading
import time
from dataclasses import dataclass

MINUTE = 60
DAY = 24 * 3600
MAX_KEYS = 100_000  # past this many keys, those whose window has ended are forgotten (memory stays bounded)
# An IPv6 network is shared by one subscriber: providers give a home line or a phone a /64 or more (RIPE-690), and the
# device picks addresses inside it freely (privacy addresses, RFC 8981). So the limits count an IPv6 client per /64.
IPV6_NETWORK_BITS = 64


class RateLimit:
    """At most `limit` hits per key in a window of `seconds`. wait() and add() are not locked (QuestionLimits holds
    one lock over its five limits); take() is both in one locked step, for a limit used on its own."""

    def __init__(self, limit: int, seconds: float, clock=time.monotonic):
        self.limit, self.seconds, self.clock = limit, seconds, clock
        self._windows: dict[str, tuple[float, int]] = {}  # key -> (window start, hits in it)
        self._lock = threading.Lock()

    def take(self, key: str) -> int:
        """0 when the hit is counted, else the whole seconds to wait (and nothing is counted)."""
        with self._lock:
            if (wait := self.wait(key)) > 0:
                return math.ceil(wait)
            self.add(key)
            return 0

    def wait(self, key: str) -> float:
        """0 when the key may have one more hit now, else the seconds until its window ends."""
        start, hits = self._current(key)
        return 0.0 if hits < self.limit else start + self.seconds - self.clock()

    def add(self, key: str) -> None:
        start, hits = self._current(key)
        self._windows[key] = (start, hits + 1)
        if len(self._windows) > MAX_KEYS:
            now = self.clock()
            self._windows = {k: w for k, w in self._windows.items() if now - w[0] < self.seconds}

    def _current(self, key: str) -> tuple[float, int]:
        now = self.clock()
        start, hits = self._windows.get(key, (now, 0))
        return (start, hits) if now - start < self.seconds else (now, 0)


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


class QuestionLimits:
    """The five limits a question must pass. take() counts it against all of them, or refuses it."""

    def __init__(self, user_per_minute: int, user_per_day: int, address_per_minute: int, address_per_day: int,
                 server_per_day: int, clock=time.monotonic):
        if address_per_day >= server_per_day:  # a client can collect several ids; its address is fixed
            raise ValueError(f"the daily limit per address ({address_per_day}) must be below the server's "
                             f"({server_per_day}): otherwise one address can use up every student's questions")
        # (limit, whose key, message). The messages follow common error-message guidance (NN/g, GOV.UK, Microsoft):
        # name the limit rather than judge the student, say when they can ask again, and apologise only when the
        # whole service is down for everyone (the server budget), which is not the student's doing.
        self._checks = [
            (RateLimit(user_per_minute, MINUTE, clock), "user",
             "The limit is {limit} questions a minute. You can ask your next question in {wait}."),
            (RateLimit(user_per_day, DAY, clock), "user",
             "The limit is {limit} questions a day. You can ask your next question in {wait}."),
            (RateLimit(address_per_minute, MINUTE, clock), "address",
             "Your network has reached its limit of {limit} questions a minute. Please try again in {wait}."),
            (RateLimit(address_per_day, DAY, clock), "address",
             "Your network has reached its limit of {limit} questions a day. Please try again in {wait}."),
            (RateLimit(server_per_day, DAY, clock), "server",
             "Sorry, the assistant has answered all the questions it can today. It is available again in {wait}."),
        ]
        self._lock = threading.Lock()  # the API answers several questions at once, each in its own thread

    def take(self, user: str, address: str) -> Refusal | None:
        """None: the question is counted and may be answered. A Refusal: it is counted nowhere (so a refused
        question never uses up the address's or the server's share)."""
        keys = {"user": user, "address": address, "server": ""}
        with self._lock:
            for limit, whose, message in self._checks:
                if (wait := limit.wait(keys[whose])) > 0:
                    seconds = math.ceil(wait)
                    return Refusal(seconds, message.format(limit=limit.limit, wait=duration(seconds)))
            for limit, whose, _ in self._checks:
                limit.add(keys[whose])
        return None


def duration(seconds: int) -> str:
    """45 -> '45 seconds', 600 -> '10 minutes', 86400 -> '24 hours' (rounded up: never sooner than it is)."""
    for size, unit in ((3600, "hour"), (60, "minute")):
        if seconds >= 2 * size:
            n = math.ceil(seconds / size)
            return f"{n} {unit}s"
    return f"{seconds} second" + ("" if seconds == 1 else "s")
