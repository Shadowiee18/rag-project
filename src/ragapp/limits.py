"""How many questions the API answers: per student, and in total per day.

Every question costs 2-3 calls to the shared LLM server. Only a student with an invite code can ask (invites.py), so
the limits count:
- the student (their code's hash), per minute and per day. A code used on two devices is one student: sharing a code
  shares its limits, it never makes more of them;
- the whole server per day: the shared LLM server never gets more than this budget, whoever asks. One student's daily
  limit is below it (checked at start), so one code never uses up the day for everyone.

There is no limit per network address: every question already belongs to a code, and all students behind one campus
network would share it.

Fixed windows: a key's count starts at its first question and starts again `seconds` later. Simple, at the cost of
up to twice the limit across the end of one window and the start of the next. The counts live in Redis, so that
several copies of the API behind a load balancer see the same counts.

A question is counted before it is answered, so the limits hold however many answers run at once. If the answer
then fails because a service was down (the API's 503, "try again"), give_back() takes it out of every count again.
So the budgets count questions that got an answer, a bug, a student who left or a copy that crashed mid-answer
(nothing is left to give it back): a question given back may still
have made LLM calls (an answer past its deadline did). Those calls are bounded all the same: one answer at a time per
student (answer_slots.py), each within the deadline, and none while the LLM server counts as down (llm.breaker).
"""

import math
import uuid
from dataclasses import dataclass, field

MINUTE = 60
DAY = 24 * 3600


@dataclass(frozen=True)
class Refusal:
    retry_after: int  # seconds, for the Retry-After header
    message: str  # for the student


# Fixed windows in Redis, one key per window: its value is the hit count, and Redis deletes the key when the window
# ends (PEXPIRE, set at the first hit). The script checks every window first and counts the hit in all of them only
# when none is full, so a refused hit is counted nowhere. Redis runs a script as one step, with no other command in
# between: two API copies can never both take the last hit of a window. (INCR then EXPIRE as two separate commands
# could leave a key without expiry if the client failed in between; in the script both happen or neither.)
# KEYS: the window keys. ARGV: limit and length in milliseconds per window. Returns {0, end of each window} when
# counted (PEXPIRETIME: the Unix time in ms its key is deleted), else {position of the first full window (from 1),
# milliseconds until it ends}.
TAKE_SCRIPT = """
for i, key in ipairs(KEYS) do
    if tonumber(redis.call('GET', key) or '0') >= tonumber(ARGV[2 * i - 1]) then
        local ttl = redis.call('PTTL', key)
        if ttl < 0 then ttl = tonumber(ARGV[2 * i]) end  -- no key yet (a limit of 0): a whole window
        return {i, ttl}
    end
end
local counted = {0}
for i, key in ipairs(KEYS) do
    if redis.call('INCR', key) == 1 then redis.call('PEXPIRE', key, ARGV[2 * i]) end
    counted[i + 1] = redis.call('PEXPIRETIME', key)
end
return counted
"""
# Giving a hit back: one less in each window it was counted in. A window's end never changes (its expiry is set once,
# at its first hit), so the end the hit was counted with names that window. A key with another end is a newer window,
# which never counted this hit: it is left alone, as is a window that already ended (the hit no longer counts there).
# A hit is given back once: the first give-back leaves a marker (until the hit's last window ends), and a second one
# that finds it changes nothing, so a repeated give-back never hands out another student's question.
# KEYS: the window keys, then the hit's marker. ARGV: each window's end when the hit was counted. Returns nothing.
GIVE_BACK_SCRIPT = """
local marker, last_end = KEYS[#KEYS], 0
for i = 1, #KEYS - 1 do last_end = math.max(last_end, tonumber(ARGV[i])) end
if not redis.call('SET', marker, '1', 'NX', 'PXAT', last_end) then return end
for i = 1, #KEYS - 1 do
    if redis.call('PEXPIRETIME', KEYS[i]) == tonumber(ARGV[i]) and tonumber(redis.call('GET', KEYS[i]) or '0') > 0 then
        redis.call('DECR', KEYS[i])
    end
end
"""
KEY_PREFIX = "ragapp:limit:"


@dataclass(frozen=True)
class Counted:
    """A hit that was counted, to give back: its windows' keys, when each of those windows ends (Unix ms), and a
    random id for its give-back marker."""
    keys: tuple[str, ...]
    ends: tuple[int, ...]
    hit: str = field(default_factory=lambda: uuid.uuid4().hex)


class RedisWindows:
    """take(): one hit in every window (key, limit, seconds), or in none. Shared by every client of the same Redis."""

    def __init__(self, client):
        self._take = client.register_script(TAKE_SCRIPT)
        self._give_back = client.register_script(GIVE_BACK_SCRIPT)

    def take(self, windows: list[tuple[str, int, float]]) -> Counted | tuple[int, float]:
        """Counted, else (index of the first full window, seconds until it ends)."""
        keys = [KEY_PREFIX + key for key, _, _ in windows]
        args = [n for _, limit, seconds in windows for n in (limit, int(seconds * 1000))]
        position, *rest = self._take(keys=keys, args=args)
        return Counted(tuple(keys), tuple(rest)) if position == 0 else (position - 1, rest[0] / 1000)

    def give_back(self, counted: Counted) -> None:
        """Take a counted hit out of the windows it was counted in, once (GIVE_BACK_SCRIPT)."""
        self._give_back(keys=[*counted.keys, f"{KEY_PREFIX}given_back:{counted.hit}"], args=list(counted.ends))


class QuestionLimits:
    """The three limits a question must pass. take() counts it against all of them, or refuses it. A window's key
    names who it counts and its length, e.g. "ragapp:limit:question:user:60:<user id>"."""

    def __init__(self, client, user_per_minute: int, user_per_day: int, server_per_day: int):
        if user_per_day >= server_per_day:
            raise ValueError(f"the daily limit per student ({user_per_day}) must be below the server's "
                             f"({server_per_day}): otherwise one code can use up every student's questions")
        # (limit, seconds, whose key, message). The messages follow common error-message guidance (NN/g, GOV.UK,
        # Microsoft): name the limit rather than judge the student, say when they can ask again, and apologise only
        # when the whole service is down for everyone (the server budget), which is not the student's doing.
        self._checks = [
            (user_per_minute, MINUTE, "user",
             "The limit is {limit} questions a minute. You can ask your next question in {wait}."),
            (user_per_day, DAY, "user",
             "The limit is {limit} questions a day. You can ask your next question in {wait}."),
            (server_per_day, DAY, "server",
             "Sorry, the assistant has answered all the questions it can today. It is available again in {wait}."),
        ]
        self._windows = RedisWindows(client)
        self._client = client

    def take(self, user: str) -> Counted | Refusal:
        """Counted: the question is counted and may be answered (give it back with give_back() if a service was down).
        A Refusal: it is counted nowhere (so a refused question never uses up the server's share)."""
        keys = {"user": user, "server": ""}
        taken = self._windows.take([(_key(whose, seconds, keys[whose]), limit, seconds)
                                    for limit, seconds, whose, _ in self._checks])
        if isinstance(taken, Counted):
            return taken
        check, wait = taken
        limit, _, _, message = self._checks[check]
        seconds = math.ceil(wait)
        return Refusal(seconds, message.format(limit=limit, wait=duration(seconds)))

    def server_questions(self) -> int:
        """The questions counted in the server's daily window that is open now (0 when none is): how much of the
        day's budget is used, for the metrics. Reads one key; counts nothing."""
        return int(self._client.get(KEY_PREFIX + _key("server", DAY, "")) or 0)

    def give_back(self, counted: Counted) -> None:
        """The question was not answered because a service was down: out of the student's and the server's counts
        again, so the retry the 503 asks for costs nothing. Once only; a window that ended meanwhile stays as it is."""
        self._windows.give_back(counted)


def _key(whose: str, seconds: int, who: str) -> str:
    return f"question:{whose}:{seconds}:{who}"


def duration(seconds: int) -> str:
    """45 -> '45 seconds', 600 -> '10 minutes', 86400 -> '24 hours' (rounded up: never sooner than it is)."""
    for size, unit in ((3600, "hour"), (60, "minute")):
        if seconds >= 2 * size:
            n = math.ceil(seconds / size)
            return f"{n} {unit}s"
    return f"{seconds} second" + ("" if seconds == 1 else "s")
