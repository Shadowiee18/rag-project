"""Qdrant vector database: create the collection, store chunks, search."""

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, MatchAny, PayloadSchemaType, PointStruct,
                                  VectorParams)

from ragapp import config


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """One client per process, shared by every request: it keeps a pool of open connections (up to 100 over REST)
    instead of opening new ones for each of the several searches a question makes. With QDRANT_API_KEY it sends the
    key; over plain http (compose's own network, or this computer) the client warns once that the key is unencrypted."""
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)


def create_collection(client: QdrantClient, name: str, vector_size: int) -> None:
    """A new, empty chunk collection (a new version: reindex.py builds under a new name, never over the live one)."""
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    create_payload_indexes(client, name)


def create_payload_indexes(client: QdrantClient, name: str) -> None:
    """Indexes for every field a query filters on, so it reads the matching chunks from the index instead of checking
    every chunk: year, block and page_type (every search, build_filter), page id and chunk number (the neighbour lookup,
    neighbours.py). Made before the chunks go in, so Qdrant's vector index is built knowing them (filter-aware links).
    A keyword index also works on a list field (a merged page's block). Safe to run again on an existing collection."""
    client.create_payload_index(name, field_name="doc_id", field_schema=PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, field_name="chunk_index", field_schema=PayloadSchemaType.INTEGER)
    for field in ("year", "block", "page_type"):
        client.create_payload_index(name, field_name=field, field_schema=PayloadSchemaType.KEYWORD)


def add_chunks(client: QdrantClient, name: str, start_id: int, vectors: list[list[float]], payloads: list[dict]):
    points = [
        PointStruct(id=start_id + i, vector=vector, payload=payload)
        for i, (vector, payload) in enumerate(zip(vectors, payloads))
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


def search(
    client: QdrantClient,
    query_vector: list[float],
    k: int,
    year: str | None = None,
    blocks: list[str] | None = None,
) -> list[dict]:
    """Return the k closest chunks as dicts: the stored payload plus a 'score' and the Qdrant 'point_id'."""
    result = client.query_points(
        collection_name=config.COLLECTION,
        query=query_vector,
        query_filter=build_filter(year, blocks),
        limit=k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score, "point_id": point.id} for point in result.points]
