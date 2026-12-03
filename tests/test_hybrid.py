"""Hybrid search with a ColBERT rerank as one Qdrant query (retrieve.hybrid_search -> store.search). What the query
does with the vectors is tested on Qdrant's in-memory mode in test_store.py; here, which vectors it gets."""

import numpy as np
import pytest

import ragapp.bm25 as bm25
import ragapp.rag as rag
import ragapp.retrieve as retrieve
from ragapp import config


def test_every_query_is_searched_and_colbert_scores_against_the_original_question(monkeypatch):
    """A meaning vector and a BM25 vector per query (the question, its expansion), but not a BM25 search for a query
    of stopwords only; ColBERT compares the candidates with the question itself, not with the rewrites."""
    calls = []
    monkeypatch.setattr(retrieve, "embed", lambda texts, timeout: [f"meaning({t}, {timeout} s)" for t in texts])
    monkeypatch.setattr(retrieve.bm25, "query_vector", lambda q: None if q == "is it" else f"bm25({q})")
    monkeypatch.setattr(retrieve.colbert, "query_vectors", lambda q: f"colbert({q})")
    monkeypatch.setattr(retrieve, "get_client", lambda: "client")
    monkeypatch.setattr(retrieve, "search", lambda *args: calls.append(args) or [])
    retrieve.hybrid_search("is keras allowed", ["keras backend", "is it"], 5, 30, "Year2", ["BlockB"])
    seconds = config.QUESTION_EMBED_TIMEOUT  # a question's embedding waits less than an ingest batch's
    assert calls == [("client", [f"meaning(keras backend, {seconds} s)", f"meaning(is it, {seconds} s)"], ["bm25(keras backend)"],
                      "colbert(is keras allowed)", 5, 30, "Year2", ["BlockB"])]


def test_a_question_of_only_stopwords_has_no_bm25_vector(monkeypatch):
    class EmptyQuery:
        indices = np.array([], dtype=int)
        values = np.array([])

    monkeypatch.setattr(bm25, "load_bm25", lambda: type("M", (), {"query_embed": lambda self, q: iter([EmptyQuery()])})())
    assert bm25.query_vector("is it") is None


@pytest.mark.parametrize("k,pool", [(5, 30), (10, 30), (40, 40)])
def test_the_apps_top_chunks_are_the_evals_first_ones(monkeypatch, k, pool):
    """The app asks the retriever for 5 chunks, the eval for 10: the eval's first 5 must be what the app gives the
    LLM. Both fuse and rerank the same RERANK_CANDIDATES pool (more only when k is larger), and only the cut differs."""
    seen = []
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 30)
    monkeypatch.setattr(retrieve, "hybrid_search", lambda question, queries, k, pool, year, blocks:
                        seen.append((k, pool)) or [])
    retrieve.CourseRetriever(queries=["q"], k=k).invoke("q")
    assert seen == [(k, pool)]


def test_answer_retrieves_retrieve_k_chunks_from_the_full_pool(monkeypatch):
    """The eval's retrieve_k=10 (to see where pages rank) asks for 10 chunks; the model still reads only k=5."""
    seen = {}

    def fake_search(question, queries, k, pool, year=None, blocks=None):
        seen.update(k=k, pool=pool)
        return [{"doc_id": f"d{i}", "chunk_index": 0, "title": "T", "source": "s", "text": "t", "score": 0.5}
                for i in range(k)]

    monkeypatch.setattr(config, "RERANK_CANDIDATES", 30)
    monkeypatch.setattr(config, "NEIGHBOURS", 0)
    monkeypatch.setattr(rag, "search_queries", lambda question, student: [question])
    monkeypatch.setattr(retrieve, "hybrid_search", fake_search)
    monkeypatch.setattr(rag, "generate", lambda question, chunks, student, calendar=(), on_token=None: "answer")
    out = rag.answer("vpn", k=5, retrieve_k=10)
    assert seen == {"k": 10, "pool": 30}
    assert len(out["chunks"]) == 10 and len(out["context"]) == 5
