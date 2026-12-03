"""Answer slots: how many questions are answered at the same time (config.MAX_CONCURRENT_ANSWERS).

A question that finds no free slot gets 503 at once (api.py): better than a queue that grows while the shared LLM
server is slow. take() gives a slot's token, or None when every slot is taken; give_back(token) frees that slot.
The slots are in Redis, shared by every API copy that uses it, so the limit holds for all of them together (it
protects the shared LLM server, which every copy calls).
"""

import uuid


# The slots are a Redis sorted set: one member per answer in progress (a random token), scored with the time its slot
# runs out. A copy that crashes mid-answer never gives its slot back; its member then just runs out, and the next
# take() removes it. Redis runs the script as one step, so two copies can never both take the last free slot. TIME is
# Redis's own clock, the same for every copy (allowed in scripts since Redis 5).
# KEYS[1]: the set. ARGV: number of slots, how long a slot lasts (ms), the new token. Returns 1 when taken, else 0.
TAKE_SCRIPT = """
local now = redis.call('TIME')
local now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now_ms)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
redis.call('ZADD', KEYS[1], now_ms + tonumber(ARGV[2]), ARGV[3])
return 1
"""
KEY = "ragapp:answer_slots"


class AnswerSlots:
    def __init__(self, client, size: int, seconds: float):
        """seconds: how long a slot lasts if it is never given back. Longer than an answer can take
        (ANSWER_DEADLINE_SECONDS), so a slow answer keeps its slot until it is done."""
        self.client, self.size, self.seconds = client, size, seconds
        self._take = client.register_script(TAKE_SCRIPT)

    def take(self) -> str | None:
        token = uuid.uuid4().hex
        return token if self._take(keys=[KEY], args=[self.size, int(self.seconds * 1000), token]) else None

    def give_back(self, token: str) -> None:
        self.client.zrem(KEY, token)
