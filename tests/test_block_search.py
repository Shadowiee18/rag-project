"""The block search (a second search over the scope's own pages) and the intent label that turns it on.
No Ollama, Qdrant or course data needed."""

from datetime import date

import ragapp.intent as intent
import ragapp.retrieve as retrieve
from ragapp.store import build_filter

TODAY = date(2026, 11, 26)


def test_block_only_filter_leaves_out_the_shared_pages():
    f = build_filter("Year2", ["BlockC"], shared=False)
    assert {c.key: list(c.match.any) for c in f.must} == {"year": ["Year2"], "block": ["BlockC"]}
    assert [c.key for c in f.must_not] == ["page_type"]  # templates stay out


def record_searches(monkeypatch):
    calls = []
    monkeypatch.setattr(retrieve, "embed", lambda texts: [[0.0] for _ in texts])
    monkeypatch.setattr(retrieve, "get_client", lambda: None)
    monkeypatch.setattr(retrieve, "search", lambda client, v, k, year=None, blocks=None, shared=True:
                        calls.append(("dense", year, tuple(blocks or ()), shared)) or [])
    monkeypatch.setattr(retrieve, "bm25_search", lambda q, k, year=None, blocks=None, shared=True:
                        calls.append(("bm25", year, tuple(blocks or ()), shared)) or [])
    return calls


def test_block_search_repeats_every_search_without_the_shared_pages(monkeypatch):
    calls = record_searches(monkeypatch)
    retrieve.retrieve_many(["q1", "q2"], 5, "when is our demo", "Year2", "BlockB", TODAY, block_search=True)
    shared = [c for c in calls if c[3]]
    own = [c for c in calls if not c[3]]
    assert len(shared) == len(own) == 4  # 2 queries x (dense + BM25), once with and once without shared pages
    assert {c[1:3] for c in own} == {("Year2", ("BlockB",))}


def test_no_block_search_without_a_scope(monkeypatch):
    calls = record_searches(monkeypatch)
    retrieve.retrieve_many(["q"], 5, "how do I install python", None, None, TODAY, block_search=True)
    assert all(c[3] for c in calls) and len(calls) == 2


def test_default_is_one_search(monkeypatch):
    calls = record_searches(monkeypatch)
    retrieve.retrieve_many(["q"], 5, "when is our demo", "Year2", "BlockB", TODAY)
    assert all(c[3] for c in calls) and len(calls) == 2


def test_label_is_parsed_from_the_reply():
    assert intent.parse('{"about": "block"}') == "block"
    assert intent.parse('Sure: {"about" : "general"}') == "general"
    assert intent.parse("no idea") is None


def test_classify_sends_the_asker_and_question(monkeypatch):
    seen = []
    monkeypatch.setattr(intent.llm, "chat", lambda messages: seen.append(messages[0]["content"]) or '{"about": "block"}')
    asker = intent.asker_line("Year2", "BlockB", TODAY)
    assert asker == "a Year 2 Block B student, on 2026-11-26"
    assert intent.classify("when is our demo?", asker) == "block"
    assert "Asked by: a Year 2 Block B student" in seen[0] and "Question: when is our demo?" in seen[0]
    assert intent.asker_line(None, None, TODAY) == ""
