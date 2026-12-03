"""Qdrant vector database: create the collection, store chunks, search (hybrid search + ColBERT rerank in one query)."""

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, HnswConfigDiff, MatchAny, Modifier,
                                  MultiVectorComparator, MultiVectorConfig, PayloadSchemaType, PointStruct, Prefetch,
                                  Rrf, RrfQuery, SparseVectorParams, VectorParams)

from ragapp import config

DENSE, KEYWORDS, WORDS = "dense", "bm25", "colbert"  # each chunk's three vectors (create_collection)
RRF_K = 61  # see candidates()


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """One client per process, shared by every request: it keeps a pool of open connections (up to 100 over REST)
    instead of opening new ones for each of the several searches a question makes. With QDRANT_API_KEY it sends the
    key; over plain http (compose's own network, or this computer) the client warns once that the key is unencrypted."""
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)


def create_collection(client: QdrantClient, name: str, dense_size: int, colbert_size: int) -> None:
    """A new, empty chunk collection (a new version: reindex.py builds under a new name, never over the live one).
    Every chunk is one point with three vectors: its meaning (DENSE), its words for BM25 (KEYWORDS, sparse; Qdrant
    adds the IDF part from the whole collection) and one small vector per word piece for ColBERT (WORDS)."""
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE: VectorParams(size=dense_size, distance=Distance.COSINE),
            WORDS: VectorParams(
                size=colbert_size,
                distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM),
                hnsw_config=HnswConfigDiff(m=0),  # no search graph: only used to rescore the candidates
            ),
        },
        sparse_vectors_config={KEYWORDS: SparseVectorParams(modifier=Modifier.IDF)},
    )
    create_payload_indexes(client, name)


def missing_vectors(client: QdrantClient, name: str) -> list[str]:
    """The vectors search needs that this collection lacks: all three for a version built before they shared one
    collection (it held only the meaning vectors, without a name)."""
    params = client.get_collection(name).config.params
    have = {*(params.vectors if isinstance(params.vectors, dict) else {}), *(params.sparse_vectors or {})}
    return [vector for vector in (DENSE, KEYWORDS, WORDS) if vector not in have]


def create_payload_indexes(client: QdrantClient, name: str) -> None:
    """Indexes for every field a query filters on, so it reads the matching chunks from the index instead of checking
    every chunk: year, block and page_type (every search, build_filter), page id and chunk number (the neighbour lookup,
    neighbours.py). Made before the chunks go in, so Qdrant's vector index is built knowing them (filter-aware links).
    A keyword index also works on a list field (a merged page's block). Safe to run again on an existing collection."""
    client.create_payload_index(name, field_name="doc_id", field_schema=PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, field_name="chunk_index", field_schema=PayloadSchemaType.INTEGER)
    for field in ("year", "block", "page_type"):
        client.create_payload_index(name, field_name=field, field_schema=PayloadSchemaType.KEYWORD)


def add_chunks(client: QdrantClient, name: str, start_id: int, dense: list, keywords: list, words: list,
               payloads: list[dict]) -> None:
    """Store chunks start_id, start_id + 1, ... with their three vectors (one list per kind, in chunk order)."""
    points = [
        PointStruct(id=start_id + i, vector={DENSE: d, KEYWORDS: k, WORDS: w}, payload=payload)
        for i, (d, k, w, payload) in enumerate(zip(dense, keywords, words, payloads))
    ]
    client.upsert(collection_name=name, points=points)


def build_filter(year: str | None, blocks: list[str] | None) -> Filter:
    """Keep chunks from this year (and these blocks), plus chunks that belong to no year/block.
    Leave out template pages (cleaning.py tags them).

    The "" option matters: shared Study Content pages have no year, and must stay searchable.
    """
    must = []
    if year:
        must.append(FieldCondition(key="year", match=MatchAny(any=[year, ""])))
        if blocks:
            must.append(FieldCondition(key="block", match=MatchAny(any=[*blocks, ""])))
    must_not = [FieldCondition(key="page_type", match=MatchAny(any=["template"]))]
    return Filter(must=must, must_not=must_not)


def candidates(dense: list, keywords: list, pool: int) -> Prefetch:
    """Hybrid search: a meaning search per dense query vector and a BM25 search per sparse one, each 2 * pool deep,
    merged with reciprocal rank fusion into the `pool` best chunks. Each chunk scores sum(1 / (60 + rank)) over the
    lists it is in, ranks counted from 1. Qdrant counts them from 0 and computes 1 / (k + rank), hence k = 61."""
    depth = 2 * pool
    searches = ([Prefetch(query=vector, using=DENSE, limit=depth) for vector in dense]
                + [Prefetch(query=vector, using=KEYWORDS, limit=depth) for vector in keywords])
    return Prefetch(prefetch=searches, query=RrfQuery(rrf=Rrf(k=RRF_K)), limit=pool)


def search(
    client: QdrantClient,
    dense: list,
    keywords: list,
    words: list,
    k: int,
    pool: int,
    year: str | None = None,
    blocks: list[str] | None = None,
) -> list[dict]:
    """One Qdrant query: hybrid search for `pool` candidates (candidates()), then ColBERT rescores them with the
    question's word-piece vectors `words` (MaxSim: for each question word piece the best-matching chunk word piece,
    summed). Every step searches only the year/block filter's chunks. The k best, as dicts: the stored payload plus
    the ColBERT 'score' and the Qdrant 'point_id'. The pool does not depend on k: the first 5 of k=10 are k=5."""
    result = client.query_points(
        collection_name=config.COLLECTION,
        prefetch=candidates(dense, keywords, pool),
        query=words,
        using=WORDS,
        query_filter=build_filter(year, blocks),
        limit=k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score, "point_id": point.id} for point in result.points]
