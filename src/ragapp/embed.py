"""Turn text into vectors with the local Ollama embedding model."""

from functools import lru_cache

import ollama

from ragapp import config


@lru_cache(maxsize=1)
def _client() -> ollama.Client:
    """One client per process (it keeps its connection), with a timeout: the library's default is to wait forever."""
    return ollama.Client(timeout=config.OLLAMA_TIMEOUT)


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returns one vector per text, in the same order."""
    response = _client().embed(model=config.EMBED_MODEL, input=texts)
    return response.embeddings
