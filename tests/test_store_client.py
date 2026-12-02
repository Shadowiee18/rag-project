"""The shared Qdrant client (store.get_client) connects with the API key from the settings, when there is one."""

import pytest

from ragapp import config, store


@pytest.fixture
def made(monkeypatch):
    """The arguments get_client builds its QdrantClient with (no connection is made)."""
    calls = []
    monkeypatch.setattr(store, "QdrantClient", lambda **kwargs: calls.append(kwargs))
    store.get_client.cache_clear()
    yield calls
    store.get_client.cache_clear()


def test_the_client_sends_the_qdrant_api_key(monkeypatch, made):
    monkeypatch.setattr(config, "QDRANT_API_KEY", "a-key")
    store.get_client()
    assert made == [{"url": config.QDRANT_URL, "api_key": "a-key"}]


def test_without_a_key_none_is_sent(monkeypatch, made):
    """A Qdrant started without a key (an older local setup) still works."""
    monkeypatch.setattr(config, "QDRANT_API_KEY", None)
    store.get_client()
    assert made == [{"url": config.QDRANT_URL, "api_key": None}]
