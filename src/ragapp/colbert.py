"""Late-interaction (ColBERT) reranking: the heavy model work on chunks moves from query time to indexing time.

A cross-encoder reads question + chunk together, so every question needs a model run per candidate.
ColBERT encodes them separately, keeping one small vector per word piece (not one per chunk):
- indexing time (once): every chunk -> its word-piece vectors, stored with the chunk's other vectors in Qdrant
- query time: only the question goes through the model; Qdrant scores each candidate with MaxSim
  (for every question word, the best-matching chunk word; summed), in the same query as the search (store.search).
"""

from functools import lru_cache

from fastembed import LateInteractionTextEmbedding

from ragapp import config


@lru_cache(maxsize=1)  # load once per process
def load_colbert() -> LateInteractionTextEmbedding:
    return LateInteractionTextEmbedding(config.COLBERT_MODEL, cache_dir=str(config.MODEL_CACHE))


def vectors(texts: list[str]) -> list[list[list[float]]]:
    """Indexing time: per chunk text, one vector per word piece."""
    return [matrix.tolist() for matrix in load_colbert().embed(texts)]


def query_vectors(question: str) -> list[list[float]]:
    """Query time: one vector per question word piece."""
    return next(iter(load_colbert().query_embed(question))).tolist()
