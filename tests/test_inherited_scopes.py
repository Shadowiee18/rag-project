"""E2 preparation: module pages inherit their blocks from the course map (ingest 'scopes' payload), and only the
block search's filter (store.own_pages_filter) reads them; the normal filter (build_filter) is unchanged.
The filters run in Qdrant's in-memory local mode (part of qdrant-client, no server), on made-up chunks."""

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import ragapp.ingest as ingest
from ragapp.course_map import Link, build_structure
from ragapp.documents import Document
from ragapp.store import build_filter, own_pages_filter

SECTIONS = ("Study Content",)


def page(doc_id, year="", block="", page_type="content"):
    return Document(id=doc_id, text="Some text. " * 40, source="https://example.org/" + doc_id,
                    metadata={"year": year, "block": block, "title": doc_id, "page_type": page_type})


DOCS = [page("Year2/BlockB", "Year2", "BlockB"), page("Year2/BlockC", "Year2", "BlockC"),
        page("Year1/BlockA", "Year1", "BlockA"),
        page("Study Content/MLOps II"), page("Study Content/MLOps II/1. Intro"), page("Study Content/NLP"),
        page("General/VPNAccess"), page("Templates/Example", page_type="template")]


@pytest.fixture
def course_map():
    cm = build_structure(DOCS, SECTIONS)
    cm.links = [Link("Year2/BlockB", "Study Content/MLOps II"), Link("Year1/BlockA", "Study Content/NLP")]
    return cm


@pytest.fixture
def chunks(monkeypatch, course_map):
    monkeypatch.setattr(ingest, "load_corpus", lambda: DOCS)
    monkeypatch.setattr(ingest, "load_or_empty", lambda: course_map)
    return ingest.build_chunks()


def test_ingest_gives_module_pages_their_inherited_scopes_and_nothing_else_changes(chunks):
    scopes = {c["doc_id"]: c["scopes"] for c in chunks}
    assert scopes["Study Content/MLOps II/1. Intro"] == ["Year2", "Year2/BlockB"]
    assert scopes["Study Content/NLP"] == ["Year1", "Year1/BlockA"]
    assert scopes["Year2/BlockB"] == [] and scopes["General/VPNAccess"] == []
    intro = next(c for c in chunks if c["doc_id"] == "Study Content/MLOps II/1. Intro")
    assert (intro["year"], intro["block"]) == ("", "")  # its own labels stay empty: it is still a shared page


def test_without_a_course_map_no_page_inherits(monkeypatch):
    monkeypatch.setattr(ingest, "load_corpus", lambda: DOCS)
    monkeypatch.setattr(ingest, "load_or_empty", lambda: build_structure([], SECTIONS))
    assert all(c["scopes"] == [] for c in ingest.build_chunks())


def found(chunks, query_filter) -> set[str]:
    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    client.upsert("t", points=[PointStruct(id=i, vector=[1.0, 0.0], payload=c) for i, c in enumerate(chunks)])
    points, _ = client.scroll("t", scroll_filter=query_filter, limit=100, with_payload=True)
    return {p.payload["doc_id"] for p in points}


def test_block_search_filter_finds_the_blocks_own_pages_and_the_modules_it_uses(chunks):
    assert found(chunks, own_pages_filter("Year2", ["BlockB"])) == {
        "Year2/BlockB", "Study Content/MLOps II", "Study Content/MLOps II/1. Intro"}
    assert found(chunks, own_pages_filter("Year2", ["BlockC"])) == {"Year2/BlockC"}  # uses no module
    assert found(chunks, own_pages_filter("Year2", None)) == {  # the whole year
        "Year2/BlockB", "Year2/BlockC", "Study Content/MLOps II", "Study Content/MLOps II/1. Intro"}


def test_normal_search_still_finds_every_shared_page_whatever_its_inherited_blocks(chunks):
    # A Year 2 Block C student still finds Year 1's NLP module and Block B's MLOps pages.
    assert found(chunks, build_filter("Year2", ["BlockC"])) == {
        "Year2/BlockC", "Study Content/MLOps II", "Study Content/MLOps II/1. Intro", "Study Content/NLP",
        "General/VPNAccess"}


def test_block_search_widens_to_the_blocks_modules_only_with_the_course_map_switch(chunks, monkeypatch):
    from ragapp import config

    monkeypatch.setattr(config, "COURSE_MAP_SEARCH", False)
    assert found(chunks, build_filter("Year2", ["BlockB"], shared=False)) == {"Year2/BlockB"}
    monkeypatch.setattr(config, "COURSE_MAP_SEARCH", True)
    assert found(chunks, build_filter("Year2", ["BlockB"], shared=False)) == {
        "Year2/BlockB", "Study Content/MLOps II", "Study Content/MLOps II/1. Intro"}
    # the normal search (shared pages included) is the same with the switch on
    assert found(chunks, build_filter("Year2", ["BlockC"])) == {
        "Year2/BlockC", "Study Content/MLOps II", "Study Content/MLOps II/1. Intro", "Study Content/NLP",
        "General/VPNAccess"}
