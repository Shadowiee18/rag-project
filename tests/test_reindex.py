"""Reindexing without taking search down (reindex.py), on Qdrant's in-memory mode: aliases, sparse vectors and
multivectors work there as on the server (and it refuses an alias with a collection's name, as the server does).
The real build code runs; only the embedding, BM25 and ColBERT models are faked."""

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

import ragapp.bm25 as bm25
import ragapp.colbert as colbert
import ragapp.ingest as ingest
import ragapp.reindex as reindex
from ragapp import config

# payload indexes are a no-op in the in-memory mode (the server has them); that is fine here
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

NAME = "chunks"
CHUNKS = [{"doc_id": f"page{i}", "title": "", "source": "", "section": "", "year": "", "block": "",
           "page_type": "", "chunk_index": 0, "text": f"text {i}"} for i in range(3)]


class FakeBm25:
    def embed(self, texts):
        for i, _ in enumerate(texts):
            yield type("Sparse", (), {"indices": np.array([i]), "values": np.array([1.0])})()


class FakeColbert:
    def embed(self, texts):
        return [np.array([[1.0, 0.0], [0.0, 1.0]]) for _ in texts]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "COLLECTION", NAME)
    monkeypatch.setattr(ingest, "build_chunks", lambda: [dict(c) for c in CHUNKS])
    monkeypatch.setattr(ingest, "embed", lambda texts: [[1.0, float(i)] for i, _ in enumerate(texts)])
    monkeypatch.setattr(bm25, "load_bm25", lambda: FakeBm25())
    monkeypatch.setattr(colbert, "load_colbert", lambda: FakeColbert())
    return QdrantClient(":memory:")


def live(client) -> dict[str, str]:
    """alias -> the collection it points at."""
    return {a.alias_name: a.collection_name for a in client.get_aliases().aliases}


def collections(client) -> list[str]:
    return sorted(c.name for c in client.get_collections().collections)


def version(stamp: str) -> str:
    return f"{NAME}__{stamp}"


def old_layout(client, name: str) -> None:
    """A version built before the three vectors shared one collection: only the meaning vector, without a name."""
    client.create_collection(name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))


def test_a_reindex_builds_a_new_version_and_points_the_alias_at_it(client):
    reindex.rebuild(client, "v1")
    assert live(client) == {NAME: version("v1")}
    assert client.count(NAME).count == 3  # searched by the name the app uses
    point = client.retrieve(NAME, [0], with_vectors=True)[0]
    assert set(point.vector) == {"dense", "bm25", "colbert"}  # every chunk with its three vectors


def test_the_version_that_was_live_stays_for_rollback_and_older_ones_go(client):
    for stamp in ("v1", "v2", "v3"):
        reindex.rebuild(client, stamp)
    assert live(client) == {NAME: version("v3")}
    assert collections(client) == [version("v2"), version("v3")]


def test_rollback_switches_back_to_the_version_before(client):
    reindex.rebuild(client, "v1")
    reindex.rebuild(client, "v2")
    reindex.rollback(client)
    assert live(client) == {NAME: version("v1")}
    reindex.rebuild(client, "v3")  # the next reindex keeps v1 (live before it) and drops v2
    assert collections(client) == [version("v1"), version("v3")]


def test_rollback_without_a_version_before_changes_nothing(client):
    reindex.rebuild(client, "v1")
    with pytest.raises(reindex.ReindexError, match="no earlier version"):
        reindex.rollback(client)
    assert live(client) == {NAME: version("v1")}


def test_rollback_never_switches_to_a_version_search_cannot_use(client):
    """Before the one collection, a version held only the meaning vectors: search would fail on every question."""
    old_layout(client, version("v1"))
    reindex._switch(client, version("v1"))  # live when the new code came
    reindex.rebuild(client, "v2")
    with pytest.raises(reindex.ReindexError, match="no dense, bm25, colbert vectors"):
        reindex.rollback(client)
    assert live(client) == {NAME: version("v2")}


def test_the_first_reindex_turns_a_plain_collection_into_an_alias(client):
    """Before aliases, the app's name was a plain collection. An alias cannot take a collection's name, so it is
    deleted just before the switch (search is down for that moment, once)."""
    old_layout(client, NAME)
    reindex.rebuild(client, "v1")
    assert live(client) == {NAME: version("v1")}
    assert collections(client) == [version("v1")]


def test_other_collections_are_left_alone(client):
    client.create_collection("chunks_headings__v1",  # another experiment's collection with a similar name
                             vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    for stamp in ("v1", "v2", "v3"):
        reindex.rebuild(client, stamp)
    assert "chunks_headings__v1" in collections(client)
