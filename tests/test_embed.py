"""embed.py: one Ollama client per timeout, made once (making one costs ~0.25 s: it loads the certificates)."""

from ragapp import config, embed


class FakeClient:
    made = []

    def __init__(self, timeout):
        self.timeout = timeout
        FakeClient.made.append(timeout)

    def embed(self, model, input, options=None):
        FakeClient.options = options
        return type("Response", (), {"embeddings": [[self.timeout] for _ in input]})()


def test_a_question_waits_its_own_short_timeout_and_an_ingest_batch_the_long_one(monkeypatch):
    monkeypatch.setattr(embed.ollama, "Client", FakeClient)
    embed._client.cache_clear()
    FakeClient.made = []
    assert embed.embed(["q"], timeout=config.QUESTION_EMBED_TIMEOUT) == [[config.QUESTION_EMBED_TIMEOUT]]
    assert embed.embed(["a", "b"]) == [[config.OLLAMA_TIMEOUT]] * 2
    embed.embed(["q2"], timeout=config.QUESTION_EMBED_TIMEOUT)
    assert FakeClient.made == [config.QUESTION_EMBED_TIMEOUT, config.OLLAMA_TIMEOUT]  # each made once
    embed._client.cache_clear()


def test_the_thread_budget_goes_with_every_request_and_none_leaves_ollama_its_own_choice(monkeypatch):
    """Ollama takes num_thread only with a request, not as a server setting: compose's copies share one CPU."""
    monkeypatch.setattr(embed.ollama, "Client", FakeClient)
    embed._client.cache_clear()
    monkeypatch.setattr(config, "EMBED_THREADS", 4)
    embed.embed(["q"])
    assert FakeClient.options == {"num_thread": 4}
    monkeypatch.setattr(config, "EMBED_THREADS", 0)
    embed.embed(["q"])
    assert FakeClient.options is None
    embed._client.cache_clear()
