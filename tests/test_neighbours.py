"""Neighbour chunks (neighbours.py): each chunk the model sees grows into a passage with the chunks next to it.
No Qdrant needed: the lookup is replaced by the chunks of a made-up page."""

import pytest
from langchain_core.documents import Document

import ragapp.neighbours as neighbours
import ragapp.rag as rag
import ragapp.retrieve as retrieve
from ragapp import config
from ragapp.chunking import chunk_text
from ragapp.neighbours import NeighbourExpander, runs

HEADER = "Year 2 · Block B · Tasks"
PAGE = "".join(f"sentence {i:03d}. " for i in range(700))  # ~10,000 characters: 8 chunks of 1500, overlap 200
BODIES = chunk_text(PAGE, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
STORE = {("Tasks", i): f"{HEADER}\n\n{body}" for i, body in enumerate(BODIES)}
STORE[("Other", 0)] = "Study Content · Other\n\nother page text"


def hit(doc_id, i, score=1.0):
    return Document(page_content=STORE[(doc_id, i)], metadata={"doc_id": doc_id, "chunk_index": i, "score": score,
                                                               "title": doc_id, "source": ""})


@pytest.fixture(autouse=True)
def fake_lookup(monkeypatch):
    asked = []

    def fetch(wanted):
        asked.append({doc: sorted(indexes) for doc, indexes in wanted.items()})
        return {(doc, i): STORE[(doc, i)] for doc, indexes in wanted.items() for i in indexes if (doc, i) in STORE}

    monkeypatch.setattr(neighbours, "fetch_texts", fetch)
    return asked


def test_runs_group_chunk_numbers_that_follow_each_other():
    assert runs([9, 3, 5, 4, 10]) == [[3, 4, 5], [9, 10]]
    assert runs([]) == []


def test_a_passage_is_the_page_text_around_the_hit_without_repeated_overlap(fake_lookup):
    (passage,) = NeighbourExpander(window=1).transform_documents([hit("Tasks", 3)])
    assert passage.metadata["chunk_indexes"] == [2, 3, 4]
    assert fake_lookup == [{"Tasks": [2, 3, 4]}]
    header, body = passage.page_content.split("\n\n", 1)
    assert header == HEADER  # once, not three times
    start = 2 * (config.CHUNK_SIZE - config.CHUNK_OVERLAP)
    assert body == PAGE[start : start + len(body)]  # exactly the page's own text, in order
    assert len(body) == config.CHUNK_SIZE + 2 * (config.CHUNK_SIZE - config.CHUNK_OVERLAP)


def test_hits_next_to_each_other_merge_and_order_follows_the_best_hit():
    documents = [hit("Other", 0, 9.0), hit("Tasks", 5, 8.0), hit("Tasks", 6, 7.0), hit("Tasks", 1, 6.0)]
    passages = NeighbourExpander(window=1).transform_documents(documents)
    assert [(p.metadata["doc_id"], p.metadata["chunk_indexes"]) for p in passages] == [
        ("Other", [0]),           # a page with one chunk: nothing to add
        ("Tasks", [4, 5, 6, 7]),  # hits 5 and 6 share one passage
        ("Tasks", [0, 1, 2]),     # the page starts at chunk 0
    ]
    assert passages[1].metadata["score"] == 8.0  # the passage keeps its best hit's metadata
    assert len(passages) <= len(documents)


def test_the_last_chunk_of_a_page_has_no_next_neighbour():
    last = len(BODIES) - 1
    (passage,) = NeighbourExpander(window=1).transform_documents([hit("Tasks", last)])
    assert passage.metadata["chunk_indexes"] == [last - 1, last]
    assert passage.page_content.endswith(PAGE[-50:])


def test_window_zero_changes_nothing(fake_lookup):
    documents = [hit("Tasks", 3)]
    assert NeighbourExpander(window=0).transform_documents(documents) == documents
    assert fake_lookup == []


def test_the_lookup_is_one_query_for_all_pages(monkeypatch):
    seen = {}

    class FakeClient:
        def scroll(self, collection_name, scroll_filter, limit, with_payload, with_vectors):
            seen.update(collection=collection_name, filter=scroll_filter, limit=limit)
            point = type("P", (), {"payload": {"doc_id": "Tasks", "chunk_index": 2, "text": "t"}})()
            return [point], None

    monkeypatch.undo()  # the autouse fake replaced fetch_texts; test the real one
    monkeypatch.setattr(neighbours, "get_client", lambda: FakeClient())
    assert neighbours.fetch_texts({"Tasks": {2, 3}, "Other": {0}}) == {("Tasks", 2): "t"}
    assert seen["collection"] == config.COLLECTION and seen["limit"] == 3
    per_page = {f.must[0].match.value: list(f.must[1].match.any) for f in seen["filter"].should}
    assert per_page == {"Tasks": [2, 3], "Other": [0]}


def test_a_page_is_its_chunks_joined_without_the_overlap(monkeypatch):
    """The week plan reads a block page from the index: its chunks, in order, read page by page (scroll pages of
    2 here), give back exactly the page text that was chunked."""
    stored = [{"doc_id": "Tasks", "chunk_index": i, "text": text} for (page, i), text in STORE.items() if page == "Tasks"]
    seen = []

    class FakeClient:
        def scroll(self, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
            seen.append((collection_name, scroll_filter.must[0].match.value))
            start = offset or 0
            batch = [type("P", (), {"payload": p})() for p in reversed(stored)][start : start + 2]  # any order
            return batch, (start + 2 if start + 2 < len(stored) else None)

    monkeypatch.setattr(neighbours, "get_client", lambda: FakeClient())
    monkeypatch.setattr(neighbours, "SCROLL_BATCH", 2)
    assert neighbours.page_text("Tasks") == PAGE
    assert set(seen) == {(config.COLLECTION, "Tasks")}


def test_a_page_that_is_not_indexed_is_empty(monkeypatch):
    monkeypatch.setattr(neighbours, "get_client", lambda: type("C", (), {"scroll": lambda self, **kw: ([], None)})())
    assert neighbours.page_text("Year9/BlockZ") == ""


@pytest.fixture
def pipeline(monkeypatch):
    found = [{**hit("Tasks", 5).metadata, "text": STORE[("Tasks", 5)]},
             {**hit("Other", 0).metadata, "text": STORE[("Other", 0)]}]
    seen = {}
    monkeypatch.setattr(rag, "search_queries", lambda question, student: [question])
    monkeypatch.setattr(retrieve, "retrieve_many", lambda *a, **k: [dict(c) for c in found])
    monkeypatch.setattr(retrieve, "colbert_rerank", lambda question, chunks: chunks)
    monkeypatch.setattr(rag, "generate", lambda question, chunks, student, calendar=(), on_token=None: seen.update(chunks=chunks) or "a")
    return seen


def test_without_neighbours_the_model_reads_the_top_chunks(pipeline, monkeypatch):
    monkeypatch.setattr(config, "NEIGHBOURS", 0)
    out = rag.answer("q", k=2)
    assert out["context"] == out["chunks"][:2] == pipeline["chunks"]


def test_with_neighbours_the_model_reads_passages_and_cites_them(pipeline, monkeypatch):
    monkeypatch.setattr(config, "NEIGHBOURS", 1)
    out = rag.answer("q", k=2, retrieve_k=2)
    assert [c["chunk_indexes"] for c in pipeline["chunks"]] == [[4, 5, 6], [0]]
    assert out["context"] == pipeline["chunks"]
    assert [s["doc_id"] for s in out["sources"]] == ["Tasks", "Other"]  # [1] and [2] are the passages
    assert [c["chunk_index"] for c in out["chunks"]] == [5, 0]  # the ranking itself is unchanged
