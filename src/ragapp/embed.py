"""Turn text into vectors with the local Ollama embedding model."""

from functools import lru_cache

import ollama

from ragapp import config


@lru_cache
def _client(timeout: float) -> ollama.Client:
    """One client per timeout per process, made once (it keeps its connection; making one takes ~0.25 s), with a
    timeout: the library's default is to wait forever. Its calls take no timeout of their own."""
    return ollama.Client(timeout=timeout)


def embed(texts: list[str], timeout: float = config.OLLAMA_TIMEOUT) -> list[list[float]]:
    """Embed a batch of texts. Returns one vector per text, in the same order. A question passes
    QUESTION_EMBED_TIMEOUT; an ingest batch waits longer."""
    options = {"num_thread": config.EMBED_THREADS} if config.EMBED_THREADS else None  # else Ollama's own choice
    response = _client(timeout).embed(model=config.EMBED_MODEL, input=texts, options=options)
    return response.embeddings
