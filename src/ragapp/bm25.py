"""BM25 keyword vectors, for the keyword half of hybrid search.

Vector search finds chunks with similar MEANING, but blurs exact rare words ("keras", "task 8", "pyspark").
BM25 finds chunks that literally contain the question's words, and the rarer a word is in the corpus, the more
it counts (IDF). Hybrid search runs both and merges the lists with reciprocal rank fusion (store.candidates).

Each chunk gets a sparse vector: word ids with BM25 term-frequency weights (fastembed "Qdrant/bm25", lower-cased,
English stemming and stopwords). Qdrant adds the IDF part itself (Modifier.IDF), so the corpus statistics stay
correct. It is stored next to the chunk's other vectors, in the same point (store.create_collection), so the
year/block filter and template exclusion work exactly as for the meaning search.
"""

from functools import lru_cache

from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector

from ragapp import config


@lru_cache(maxsize=1)  # load once per process
def load_bm25() -> SparseTextEmbedding:
    return SparseTextEmbedding(config.BM25_MODEL, cache_dir=str(config.MODEL_CACHE))


def sparse(embedding) -> SparseVector:
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def vectors(texts: list[str]) -> list[SparseVector]:
    """Indexing time: one sparse vector per chunk text."""
    return [sparse(embedding) for embedding in load_bm25().embed(texts)]


def query_vector(question: str) -> SparseVector | None:
    """Query time: the question's sparse vector, or None when it has only stopwords ("is it?"): BM25 has nothing to
    match on, so there is no keyword search for it."""
    query = next(iter(load_bm25().query_embed(question)))
    return sparse(query) if len(query.indices) else None
