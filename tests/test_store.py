"""The chunk collection (store.py): its payload indexes, and search as one query (hybrid search + ColBERT rerank),
on Qdrant's in-memory mode, which runs the same Query API (prefetch, fusion, multivectors) as the server, and in
CI on the server itself (the qdrant fixture, conftest.py)."""

import numpy as np
import pytest
from qdrant_client import models
from qdrant_client.models import PayloadSchemaType, SparseVector

from ragapp import config, store

# payload indexes are a no-op in the in-memory mode (the server has them); that is fine here
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


class RecordingClient:
    def __init__(self):
        self.indexes = {}

    def create_payload_index(self, name, field_name, field_schema):
        self.indexes[field_name] = field_schema


def test_every_field_search_filters_or_looks_up_by_has_an_index():
    """year, block and page_type are in every search's filter (build_filter); doc_id and chunk_index in the neighbour
    lookup. Without an index Qdrant checks the filter point by point; with one it reads the matching points from it."""
    client = RecordingClient()
    store.create_payload_indexes(client, "chunks")
    keyword, integer = PayloadSchemaType.KEYWORD, PayloadSchemaType.INTEGER
    assert client.indexes == {"doc_id": keyword, "chunk_index": integer,
                              "year": keyword, "block": keyword, "page_type": keyword}


NAME = "pytest_chunks"


def collection(client, monkeypatch, chunks: list[tuple[str, list, list, list]]):
    """A collection as the app searches it: per chunk (year, meaning vector, BM25 word ids, ColBERT
    vectors), as pages page0, page1, page2, ..."""
    monkeypatch.setattr(config, "COLLECTION", NAME)
    store.create_collection(client, NAME, dense_size=len(chunks[0][1]), colbert_size=len(chunks[0][3][0]))
    store.add_chunks(
        client, NAME,
        dense=[dense for _, dense, _, _ in chunks],
        keywords=[SparseVector(indices=ids, values=[1.0] * len(ids)) for _, _, ids, _ in chunks],
        words=[words for _, _, _, words in chunks],
        payloads=[{"doc_id": f"page{i}", "chunk_index": 0, "year": year, "block": "", "page_type": "", "text": ""}
                  for i, (year, _, _, _) in enumerate(chunks)],
    )
    return client


def test_a_chunk_keeps_its_point_id_from_build_to_build():
    """An update overwrites a changed chunk in place only if its id is the same as when it was first stored, in
    another process on another day (so not Python's hash(), which changes per process)."""
    assert store.point_id("Year2/BlockB", 3) == "f7f9441e-88e6-580a-b64b-e3e64e0dc8e1"
    assert len({store.point_id("Year2/BlockB", 3), store.point_id("Year2/BlockB", 4),
                store.point_id("Year2/BlockA", 3)}) == 3


def test_qdrant_fuses_the_lists_as_rrf_with_60_and_ranks_from_1(qdrant, monkeypatch):
    """The fusion moved from Python into Qdrant: every chunk must keep its score sum(1 / (60 + rank)), ranks from 1,
    over the meaning and BM25 lists of every query, or the candidates (and so the answers) would change."""
    rng = np.random.default_rng(0)
    n = 40
    client = collection(qdrant, monkeypatch, [("", rng.normal(size=4).tolist(), rng.choice(10, 3, replace=False).tolist(),
                                       rng.normal(size=(2, 4)).tolist()) for _ in range(n)])
    dense = rng.normal(size=(2, 4)).tolist()  # two queries (the question and its expansion)
    keywords = [SparseVector(indices=[1, 2], values=[1.0, 1.0]), SparseVector(indices=[3], values=[1.0])]
    fused = store.candidates(dense, keywords, pool=n)
    assert [search.limit for search in fused.prefetch] == [2 * n] * 4 and fused.limit == n

    result = client.query_points(NAME, prefetch=fused.prefetch, query=fused.query, limit=n).points
    lists = ([client.query_points(NAME, query=v, using=store.DENSE, limit=2 * n).points for v in dense]
             + [client.query_points(NAME, query=v, using=store.KEYWORDS, limit=2 * n).points for v in keywords])
    expected = {}
    for points in lists:  # the merge search did in Python before
        for rank, point in enumerate(points, start=1):
            expected[point.id] = expected.get(point.id, 0.0) + 1.0 / (60 + rank)
    assert {point.id: point.score for point in result} == pytest.approx(expected)


def test_one_query_filters_fuses_and_reranks_only_the_candidates(qdrant, monkeypatch):
    client = collection(qdrant, monkeypatch, [
        ("Year2", [1.0, 0.0], [0], [[1.0, 0.5]]),
        ("Year2", [1.0, 0.2], [1], [[1.0, 0.0]]),  # ColBERT's favourite, but third in the fusion
        ("Year2", [0.2, 1.0], [2], [[0.5, 1.0]]),  # far in meaning, but the only keyword match
        ("Year1", [1.0, 0.0], [2], [[1.0, 0.0]]),  # best everywhere, in another year
    ])

    def ids(pool):
        hits = store.search(client, dense=[[1.0, 0.0]], keywords=[SparseVector(indices=[2], values=[1.0])],
                            words=[[1.0, 0.0]], k=2, pool=pool, year="Year2")
        return [hit["doc_id"] for hit in hits]

    # fused: 2 (in both lists) and 0 (first in meaning) are the 2 candidates; ColBERT puts 0 first
    assert ids(pool=2) == ["page0", "page2"]
    assert ids(pool=3) == ["page1", "page0"]  # with 1 among the candidates, ColBERT puts it first


def test_a_collection_built_before_the_three_vectors_shared_one_lacks_them(qdrant, monkeypatch):
    client = collection(qdrant, monkeypatch, [("", [1.0, 0.0], [0], [[1.0, 0.0]])])
    assert store.missing_vectors(client, NAME) == []
    client.create_collection("pytest_old", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    assert store.missing_vectors(client, "pytest_old") == ["dense", "bm25", "colbert"]
