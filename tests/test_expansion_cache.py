"""The query-expansion cache, in Redis (a fake one in memory, a real one in CI)."""

import pytest
import redis

from ragapp.expansion_cache import DAYS, ExpansionCache


@pytest.fixture
def client(redis_server):
    return redis_server(decode_responses=True)


def cache(client, model="model-a", prompt="prompt {question}"):
    return ExpansionCache(client, model, prompt)


def test_unknown_question_is_a_miss(client):
    assert cache(client).get("keras backend") is None


def test_set_then_get(client):
    cache(client).set("keras backend", "Keras backend TensorFlow")
    assert cache(client).get("keras backend") == "Keras backend TensorFlow"


def test_case_and_extra_spaces_do_not_matter(client):
    cache(client).set("keras backend", "Keras backend TensorFlow")
    assert cache(client).get("  Keras   BACKEND ") == "Keras backend TensorFlow"


def test_other_words_are_another_question(client):
    cache(client).set("keras backend", "Keras backend TensorFlow")
    assert cache(client).get("keras backends") is None


def test_another_model_or_prompt_asks_again(client):
    cache(client).set("keras backend", "Keras backend TensorFlow")
    assert cache(client, model="model-b").get("keras backend") is None
    assert cache(client, prompt="new prompt {question}").get("keras backend") is None


def test_entries_expire_after_30_days(client):
    cache(client).set("keras backend", "Keras backend TensorFlow")
    (key,) = client.keys("ragapp:expansion:*")
    assert DAYS == 30
    assert DAYS * 24 * 3600 - 60 < client.ttl(key) <= DAYS * 24 * 3600


class RedisDown:
    def get(self, key):
        raise redis.ConnectionError("no route to host")

    def set(self, key, value, ex=None):
        raise redis.ConnectionError("no route to host")


def test_redis_down_is_a_miss_not_an_error():
    down = cache(RedisDown())
    assert down.get("keras backend") is None
    down.set("keras backend", "Keras backend TensorFlow")  # no exception: the answer goes on without the cache


def test_key_holds_no_question_text(client):
    cache(client).set("keras backend", "Keras backend TensorFlow")
    (key,) = client.keys("ragapp:expansion:*")
    assert "keras" not in key.lower()
