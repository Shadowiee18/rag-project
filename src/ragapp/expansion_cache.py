"""The query expansions the LLM already wrote (rewrite.expand_query), kept in Redis so a repeated question costs one
call to the shared LLM server instead of two.

The expansion depends only on the question, the model and the prompt, so those three make the key: the question with
case and extra spaces ignored ("Keras  Backend" is "keras backend"), hashed with the model name and the prompt text.
A new model or a changed prompt makes new keys, so nobody gets an expansion the current setup would not write; the
old entries run out on their own. The student's year/block are not in the key: the expansion never sees them
(search_queries adds them afterwards).

Each entry lasts DAYS from when it was written. The key is a hash, so Redis holds no question text in its key names.
A cache is never worth a failed answer: if Redis does not answer, get() says "not cached" and set() does nothing.
"""

import hashlib

import redis

from ragapp import logs

DAYS = 30  # long enough for repeats across a block; short enough that course-page changes reach new expansions


class ExpansionCache:
    """One Redis string per question, "ragapp:expansion:<sha256>". The client must be made with
    decode_responses=True (shared_state.py), so values come back as text."""

    def __init__(self, client, model: str, prompt: str):
        self.client = client
        self.model = model
        self.prompt = prompt

    def get(self, question: str) -> str | None:
        """The cached expansion, or None: not cached, or Redis did not answer (then the LLM is asked, as before)."""
        try:
            return self.client.get(self._key(question))
        except redis.RedisError as error:
            logs.log.warning("expansion cache unavailable: %s", type(error).__name__)  # its message names Redis's address
            return None

    def set(self, question: str, expansion: str) -> None:
        """Keep it for DAYS. If Redis does not answer, the answer goes on without it."""
        try:
            self.client.set(self._key(question), expansion, ex=DAYS * 24 * 3600)
        except redis.RedisError as error:
            logs.log.warning("expansion cache unavailable: %s", type(error).__name__)

    def _key(self, question: str) -> str:
        normalised = " ".join(question.lower().split())
        digest = hashlib.sha256("\n".join([self.model, self.prompt, normalised]).encode()).hexdigest()
        return f"ragapp:expansion:{digest}"
