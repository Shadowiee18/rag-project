"""embed.py: one Ollama client per timeout, made once (making one costs ~0.25 s: it loads the certificates)."""

from ragapp import config, embed


class FakeClient:
    made = []

    def __init__(self, timeout):
        self.timeout = timeout
        FakeClient.made.append(timeout)

    def embed(self, model, input):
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
