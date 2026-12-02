"""Qdrant vector database: create the collection, store chunks, search."""

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, MatchAny, PayloadSchemaType, PointStruct,
                                  VectorParams)

from ragapp import config
from ragapp.course_map import scope_key


def get_client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL)


def recreate_collection(client: QdrantClient, vector_size: int) -> None:
    """Start from an empty collection, so re-running ingest never leaves old chunks behind."""
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)
    client.create_collection(
        collection_name=config.COLLECTION,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    create_payload_indexes(client)


def create_payload_indexes(client: QdrantClient) -> None:
    """Indexes for looking chunks up by page id and chunk number (neighbours.py), so that lookup stays one fast
    query at any corpus size instead of a scan. Safe to run again on an existing collection."""
    client.create_payload_index(config.COLLECTION, field_name="doc_id", field_schema=PayloadSchemaType.KEYWORD)
    client.create_payload_index(config.COLLECTION, field_name="chunk_index", field_schema=PayloadSchemaType.INTEGER)


def add_chunks(client: QdrantClient, start_id: int, vectors: list[list[float]], payloads: list[dict]) -> None:
    points = [
        PointStruct(id=start_id + i, vector=vector, payload=payload)
        for i, (vector, payload) in enumerate(zip(vectors, payloads))
    ]
    client.upsert(collection_name=config.COLLECTION, points=points)


def build_filter(year: str | None, blocks: list[str] | None, shared: bool = True) -> Filter:
    """Keep chunks from this year (and these blocks), plus chunks that belong to no year/block.
    Leave out template pages (cleaning.py tags them).

    The "" option matters: shared Study Content pages have no year, and must stay searchable.
    shared=False: only the year's (and blocks') own pages, for the block search (retrieve.search_lists); with
    COURSE_MAP_SEARCH also the modules those blocks use (own_pages_filter).
    """
    if not shared and year and config.COURSE_MAP_SEARCH:
        return own_pages_filter(year, blocks)
    extra = [""] if shared else []
    must = []
    if year:
        must.append(FieldCondition(key="year", match=MatchAny(any=[year, *extra])))
        if blocks:
            must.append(FieldCondition(key="block", match=MatchAny(any=[*blocks, *extra])))
    must_not = [FieldCondition(key="page_type", match=MatchAny(any=["template"]))]
    return Filter(must=must, must_not=must_not)


def own_pages_filter(year: str, blocks: list[str] | None) -> Filter:
    """The pages that belong to this year (and these blocks), for the block search with COURSE_MAP_SEARCH:
    the scope's own pages, OR module pages whose inherited 'scopes' label names it (course_map.inherited_scopes:
    the modules the block's pages refer students to). No shared pages, no templates.

    Only the block search uses it, to widen what it searches. The normal search (build_filter) ignores 'scopes', so
    no page is hidden from anyone: a Year 2 student can still find Year 1 module pages.
    """
    own = [FieldCondition(key="year", match=MatchAny(any=[year]))]
    if blocks:
        own.append(FieldCondition(key="block", match=MatchAny(any=blocks)))
    keys = [scope_key(year, block) for block in blocks] if blocks else [year]
    inherited = FieldCondition(key="scopes", match=MatchAny(any=keys))
    return Filter(should=[Filter(must=own), inherited],
                  must_not=[FieldCondition(key="page_type", match=MatchAny(any=["template"]))])


def search(
    client: QdrantClient,
    query_vector: list[float],
    k: int,
    year: str | None = None,
    blocks: list[str] | None = None,
    shared: bool = True,
) -> list[dict]:
    """Return the k closest chunks as dicts: the stored payload plus a 'score' and the Qdrant 'point_id'."""
    result = client.query_points(
        collection_name=config.COLLECTION,
        query=query_vector,
        query_filter=build_filter(year, blocks, shared),
        limit=k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score, "point_id": point.id} for point in result.points]
