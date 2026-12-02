import numpy as np

import ragapp.colbert as colbert
import ragapp.rag as rag
import ragapp.retrieve as retrieve
from ragapp import config


def chunk(i, text):
    return {"doc_id": f"d{i}", "chunk_index": 0, "title": "T", "source": "s", "text": text, "score": 0.5}


def test_answer_reranks_a_bigger_pool_then_keeps_the_best(monkeypatch):
    """The retriever searches RERANK_CANDIDATES chunks, reranks them, and returns the best retrieve_k."""
    seen = {}

    def fake_retrieve_many(queries, k, question, user_year=None, user_block=None, today=None, block_search=False):
        seen["k"] = k
        return [chunk(i, "vpn" if i == 29 else "other") for i in range(k)]

    def fake_rerank(question, chunks):  # chunks containing the question word first
        return sorted(chunks, key=lambda c: question not in c["text"])

    monkeypatch.setattr(config, "RERANK_CANDIDATES", 30)
    monkeypatch.setattr(rag, "search_queries", lambda question, student: [question])
    monkeypatch.setattr(retrieve, "retrieve_many", fake_retrieve_many)
    monkeypatch.setattr(retrieve, "colbert_rerank", fake_rerank)
    monkeypatch.setattr(rag, "generate", lambda question, chunks, student, calendar=(), on_token=None: "answer")

    out = rag.answer("vpn", k=5, retrieve_k=10)
    assert seen["k"] == 30  # searched 30, not 10
    assert len(out["chunks"]) == 10
    assert out["chunks"][0]["doc_id"] == "d29"  # the last search hit became first


def test_colbert_reorders_by_the_scores_qdrant_returns(monkeypatch):
    class FakeColbert:
        def query_embed(self, question):
            yield np.zeros((3, 4))  # 3 question word pieces, 4 numbers each

    class FakeClient:
        def query_points(self, collection_name, query, query_filter, limit):
            assert collection_name == config.COLBERT_COLLECTION
            assert sorted(query_filter.must[0].has_id) == [10, 11, 12]  # only the candidates are scored
            point = lambda i, s: type("P", (), {"id": i, "score": s})()  # noqa: E731
            return type("R", (), {"points": [point(12, 9.0), point(10, 5.0), point(11, 1.0)]})()

    monkeypatch.setattr(colbert, "load_colbert", lambda: FakeColbert())
    monkeypatch.setattr(colbert, "get_client", lambda: FakeClient())
    chunks = [{**chunk(i, "t"), "point_id": 10 + i} for i in range(3)]
    ranked = colbert.colbert_rerank("q", chunks)
    assert [c["point_id"] for c in ranked] == [12, 10, 11]
    assert ranked[0]["score"] == 9.0
