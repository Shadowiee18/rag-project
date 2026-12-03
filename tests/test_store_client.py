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


def test_the_default_address_is_ipv4(monkeypatch):
    """Compose publishes Qdrant on 127.0.0.1 only. 'localhost' makes the client try IPv6 (::1) first, which cost
    2 s per Qdrant call on Windows before falling back; the IPv4 address answers at once."""
    import importlib

    monkeypatch.delenv("QDRANT_URL", raising=False)
    try:
        assert importlib.reload(config).QDRANT_URL == "http://127.0.0.1:6333"
    finally:
        monkeypatch.undo()
        importlib.reload(config)
