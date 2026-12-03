"""Answer slots: how many questions are answered at the same time (config.MAX_CONCURRENT_ANSWERS), and how many of
those one student may hold (config.STUDENT_CONCURRENT_ANSWERS).

A question that finds no free slot gets 503 at once (api.py): better than a queue that grows while the shared LLM
server is slow. A student who already holds their share gets 429: their own earlier answer has to finish first. So
one invite code can never hold every slot and keep everyone else out.
take(user) gives a Slot, or says what is full (Full); give_back(slot) frees that slot.
The slots are in Redis, shared by every API copy that uses it, so the limits hold for all of them together (they
protect the shared LLM server, which every copy calls).
"""

import uuid
from dataclasses import dataclass
from enum import Enum


# The slots are Redis sorted sets: one member per answer in progress (a random token), scored with the time its slot
# runs out. One set holds every answer (KEYS[1]); each student has one more set with only theirs (KEYS[2]). A copy that
# crashes mid-answer never gives its slot back; its member then just runs out in both sets, and the next take()
# removes it. Redis runs the script as one step, so two copies can never both take the last free slot, nor both take
# a student's last share. TIME is Redis's own clock, the same for every copy (allowed in scripts since Redis 5).
# The student's set expires with its newest slot, so a student who stops asking leaves no key behind.
# KEYS: every answer's set, the student's set. ARGV: number of slots, the student's share, how long a slot lasts (ms),
# the new token. Returns 1 when taken, 0 when every slot is taken, 2 when the student holds their share.
TAKE_SCRIPT = """
local now = redis.call('TIME')
local now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now_ms)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now_ms)
if redis.call('ZCARD', KEYS[2]) >= tonumber(ARGV[2]) then return 2 end
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
redis.call('ZADD', KEYS[1], now_ms + tonumber(ARGV[3]), ARGV[4])
redis.call('ZADD', KEYS[2], now_ms + tonumber(ARGV[3]), ARGV[4])
redis.call('PEXPIRE', KEYS[2], ARGV[3])
return 1
"""
KEY = "ragapp:answer_slots"


class Full(Enum):
    ALL = "all"  # every slot is taken: the server is busy (503)
    STUDENT = "student"  # this student already holds their share: their own answer must finish first (429)


@dataclass(frozen=True)
class Slot:
    user: str
    token: str


def _student_key(user: str) -> str:
    return f"{KEY}:student:{user}"


class AnswerSlots:
    def __init__(self, client, size: int, seconds: float, per_student: int):
        """seconds: how long a slot lasts if it is never given back. Longer than an answer can take
        (ANSWER_DEADLINE_SECONDS), so a slow answer keeps its slot until it is done.
        per_student: how many of the `size` slots one student (one invite code) may hold at once."""
        if not 1 <= per_student <= size:
            raise ValueError(f"per_student ({per_student}) must be between 1 and the number of slots ({size})")
        self.client, self.size, self.seconds, self.per_student = client, size, seconds, per_student
        self._take = client.register_script(TAKE_SCRIPT)

    def take(self, user: str) -> Slot | Full:
        token = uuid.uuid4().hex
        taken = self._take(keys=[KEY, _student_key(user)],
                           args=[self.size, self.per_student, int(self.seconds * 1000), token])
        return {1: Slot(user, token), 0: Full.ALL, 2: Full.STUDENT}[taken]

    def give_back(self, slot: Slot) -> None:
        with self.client.pipeline() as both:  # MULTI/EXEC: both sets or neither
            both.zrem(KEY, slot.token)
            both.zrem(_student_key(slot.user), slot.token)
            both.execute()
