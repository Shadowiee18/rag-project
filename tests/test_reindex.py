"""Reindexing without taking search down (reindex.py), on Qdrant's in-memory mode: aliases, sparse vectors and
multivectors work there as on the server (and it refuses an alias with a collection's name, as the server does).
The real build code runs; only the embedding, BM25 and ColBERT models are faked. In CI also on the server itself
(the qdrant fixture, conftest.py)."""

import numpy as np
import pytest
from qdrant_client import models

import ragapp.bm25 as bm25
import ragapp.colbert as colbert
import ragapp.ingest as ingest
import ragapp.reindex as reindex
from ragapp import config, store
from ragapp.documents import Document

# payload indexes are a no-op in the in-memory mode (the server has them); that is fine here
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

NAME = "pytest_chunks"
PAGES = {f"page{i}": f"text {i}" for i in range(3)}  # doc id -> text; with 4-character chunks: 2 chunks a page
READ_CORPUS_FILE = ingest.load_corpus  # the corpus fixture replaces it


class FakeBm25:
    def embed(self, texts):
        for i, _ in enumerate(texts):
            yield type("Sparse", (), {"indices": np.array([i]), "values": np.array([1.0])})()


class FakeColbert:
    def embed(self, texts):
        return [np.array([[1.0, 0.0], [0.0, 1.0]]) for _ in texts]


@pytest.fixture
def corpus(monkeypatch) -> dict[str, str]:
    """The pages the next build or update reads; a test edits it to change the course site."""
    pages = dict(PAGES)
    monkeypatch.setattr(ingest, "load_corpus", lambda: [Document(id=doc_id, text=text, source="")
                                                        for doc_id, text in sorted(pages.items())])
    monkeypatch.setattr(config, "CHUNK_SIZE", 4)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 0)
    return pages


@pytest.fixture
def embedded(monkeypatch) -> list[str]:
    """Every chunk text the embedding model was given, in order."""
    texts = []

    def embed(batch):
        texts.extend(batch)
        return [[1.0, float(i)] for i, _ in enumerate(batch)]

    monkeypatch.setattr(ingest, "embed", embed)
    return texts


@pytest.fixture
def client(qdrant, monkeypatch, corpus, embedded):
    monkeypatch.setattr(config, "COLLECTION", NAME)
    monkeypatch.setattr(bm25, "load_bm25", lambda: FakeBm25())
    monkeypatch.setattr(colbert, "load_colbert", lambda: FakeColbert())
    return qdrant


def live(client) -> dict[str, str]:
    """alias -> the collection it points at."""
    return {a.alias_name: a.collection_name for a in client.get_aliases().aliases}


def collections(client) -> list[str]:
    return sorted(c.name for c in client.get_collections().collections)


def version(stamp: str) -> str:
    return f"{NAME}__{stamp}"


def test_a_reindex_builds_a_new_version_and_points_the_alias_at_it(client):
    reindex.rebuild(client, "v1")
    assert live(client) == {NAME: version("v1")}
    assert client.count(NAME).count == 6  # searched by the name the app uses
    point = client.retrieve(NAME, [store.point_id("page0", 0)], with_vectors=True)[0]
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


def test_other_collections_are_left_alone(client):
    client.create_collection("pytest_chunks_headings__v1",  # another experiment's collection with a similar name
                             vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    for stamp in ("v1", "v2", "v3"):
        reindex.rebuild(client, stamp)
    assert "pytest_chunks_headings__v1" in collections(client)


# Updating the live version in place (reindex --update): only changed pages are embedded again.

def stored(client) -> dict[tuple[str, int], str]:
    """(page, chunk number) -> the chunk's body, for every chunk in the live version."""
    points, _ = client.scroll(NAME, limit=100, with_payload=True)
    return {(p.payload["doc_id"], p.payload["chunk_index"]): p.payload["text"].partition("\n\n")[2] for p in points}


def test_an_update_embeds_only_the_pages_that_changed(client, corpus, embedded):
    reindex.rebuild(client, "v1")
    embedded.clear()
    corpus["page1"] = "new 1"  # changed
    corpus["page3"] = "page 3"  # new
    del corpus["page2"]  # gone from the site
    counts = reindex.update_live(client)
    assert counts == {"changed": 1, "new": 1, "gone": 1, "chunks": 4}
    assert sorted(text.partition("\n\n")[2] for text in embedded) == [" 3", "1", "new ", "page"]
    assert stored(client) == {("page0", 0): "text", ("page0", 1): " 0", ("page1", 0): "new ", ("page1", 1): "1",
                              ("page3", 0): "page", ("page3", 1): " 3"}
    assert live(client) == {NAME: version("v1")}  # the same version, changed in place: no switch
    assert reindex.update_live(client)["chunks"] == 0  # nothing changed since: nothing to embed


def test_an_update_deletes_the_chunks_a_shorter_page_no_longer_has(client, corpus):
    corpus["page0"] = "a much longer text"  # 5 chunks
    reindex.rebuild(client, "v1")
    corpus["page0"] = "short"  # 2 chunks
    reindex.update_live(client)
    assert sorted(i for page, i in stored(client) if page == "page0") == [0, 1]
    assert stored(client)[("page0", 1)] == "t"


def test_an_update_that_stopped_halfway_is_finished_by_the_next_one(client, corpus, monkeypatch):
    """Each page's first chunk, which holds the page's hash, is written after its other chunks: a page cut off
    halfway still has its old hash, so the next update does it again."""
    reindex.rebuild(client, "v1")
    corpus["page0"], corpus["page1"] = "new text 0", "new text 1"
    monkeypatch.setattr(ingest, "BATCH_SIZE", 2)
    real_add, calls = ingest.add_chunks, []

    def add_then_stop(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise ConnectionError("Qdrant went away")
        real_add(*args, **kwargs)

    monkeypatch.setattr(ingest, "add_chunks", add_then_stop)
    with pytest.raises(ConnectionError):
        reindex.update_live(client)
    monkeypatch.setattr(ingest, "add_chunks", real_add)
    assert reindex.update_live(client)["changed"] == 1  # page1 again; page0 was finished
    assert "".join(text for (page, _), text in sorted(stored(client).items()) if page == "page1") == "new text 1"
    assert reindex.update_live(client)["chunks"] == 0


def test_a_full_reindex_and_an_update_give_a_chunk_the_same_point_id(client, corpus):
    reindex.rebuild(client, "v1")
    ids = {p.id for p in client.scroll(NAME, limit=100)[0]}
    corpus["page0"] = "text 9"
    reindex.update_live(client)
    assert {p.id for p in client.scroll(NAME, limit=100)[0]} == ids  # overwritten in place, not added


def test_an_update_needs_a_live_version(client):
    with pytest.raises(reindex.ReindexError, match="not an alias yet"):
        reindex.update_live(client)


# Only one reindex, update or rollback at a time: two at once could each delete the version the other is building.

def test_a_second_run_is_refused_while_one_holds_the_lock_and_may_run_after_it(client):
    with reindex.locked(client):
        with pytest.raises(reindex.ReindexError, match="another reindex is running"):
            with reindex.locked(client):
                pass
        reindex.rebuild(client, "v1")  # the lock is not a version: the rebuild neither lists nor deletes it
        assert reindex.lock_name() in collections(client)
    assert reindex.lock_name() not in collections(client)
    with reindex.locked(client):
        reindex.rebuild(client, "v2")


def test_a_run_that_fails_gives_the_lock_back(client):
    with pytest.raises(RuntimeError):
        with reindex.locked(client):
            raise RuntimeError("embedding server down")
    assert reindex.lock_name() not in collections(client)


def test_an_update_from_a_corpus_cut_off_mid_line_deletes_nothing(client, tmp_path, monkeypatch):
    """A corpus file read while it is still being written ends in half a line: that line is not valid JSON, so the
    update stops before it deletes the pages it did not read. (A file cut exactly at a line end cannot be told from a
    shorter site: the corpus must be replaced in one step, src/ragapp/README.md.)"""
    reindex.rebuild(client, "v1")
    before = client.count(NAME).count
    path = tmp_path / "pages.jsonl"
    path.write_text('{"id": "page0", "text": "text 0", "source": ""}\n{"id": "page1", "te', encoding="utf-8")
    monkeypatch.setattr(config, "CORPUS_PATH", path)
    monkeypatch.setattr(ingest, "load_corpus", READ_CORPUS_FILE)  # the real reading, not the corpus fixture
    with pytest.raises(ValueError, match="line 2"):
        reindex.update_live(client)
    assert client.count(NAME).count == before
