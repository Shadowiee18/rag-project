"""Query time, step 1: find the chunks most similar to the question."""

import re
from datetime import date

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from ragapp import config
from ragapp.bm25 import bm25_search
from ragapp.colbert import colbert_rerank
from ragapp.embed import embed
from ragapp.resolver import block_ref_in_question, resolve_block, segments_for
from ragapp.store import get_client, search
from ragapp.student import StudentContext
from ragapp.tracing import pages, record, tracer

ORDINALS = {"first": "1", "second": "2", "third": "3"}


def year_block_in_question(question: str) -> tuple[str, list[str]]:
    """Find the year and ALL blocks the question names, in the site's folder format.

    'Year 2 Block B ...'        -> ('Year2', ['BlockB'])
    'Block A and Block B ...'   -> ('', ['BlockA', 'BlockB'])   (a question can name several blocks)
    'first-year ...'            -> ('Year1', [])
    'Y2B'                       -> ('Year2', ['BlockB'])
    """
    q = question.lower()
    year = ""
    blocks = set()

    if m := re.search(r"\by([123])([a-d])\b", q):  # Y2B
        year = m.group(1)
        blocks.add(f"Block{m.group(2).upper()}")
    elif m := re.search(r"\byear\s*([123])\b", q):  # Year 2
        year = m.group(1)
    elif m := re.search(r"\b(first|second|third)[\s-]year\b", q):  # second-year
        year = ORDINALS[m.group(1)]

    blocks.update(f"Block{letter.upper()}" for letter in re.findall(r"\bblock\s*([a-d])\b", q))
    blocks.update(f"Semester{n}" for n in re.findall(r"\bsemester\s*([12])\b", q))
    return (f"Year{year}" if year else "", sorted(blocks))


def filter_for(
    question: str, user_year: str | None, user_block: str | None, today: date | None = None
) -> tuple[str | None, list[str] | None]:
    """Year/block to filter on, in this order:
    1. the year/block the question names ("Year 1 Block C"; a block letter alone takes the student's year,
       because every year has a Block B);
    2. "next / last block" in the question, resolved from the student's block and the calendar
       (after Year 1 Block D comes Year 2 Block A; with nothing before or after, the whole year);
    3. the student's own year and block.
    Block names are mapped to the folders the year uses (Year 3: semesters)."""
    named_year, named_blocks = year_block_in_question(question)
    relative = block_ref_in_question(question)
    if named_year or named_blocks:
        year = named_year or user_year
        return (year, segments_for(year, named_blocks)) if year else (None, None)
    if not user_year:
        return None, None
    if relative:
        target = resolve_block(relative, today or date.today(), user_year, user_block or "")
        return (target.year, list(target.blocks)) if target else (user_year, None)
    own = segments_for(user_year, [user_block]) if user_block else None
    return user_year, own


def search_lists(
    client, vectors: list, queries: list[str], depth: int, year: str | None, blocks: list[str] | None,
    block_search: bool = False,
) -> list:
    """The result lists to merge: a vector search and a BM25 search per query, all over the year/block plus the
    shared pages. block_search: the same searches again over the year/block's own pages only (no shared pages),
    so the scope's pages are candidates even when shared pages fill the first lists; the reranker decides the order."""
    scopes = [True, False] if block_search and year else [True]
    return [hits for shared in scopes
            for hits in ([search(client, v, depth, year=year, blocks=blocks, shared=shared) for v in vectors]
                         + [bm25_search(q, depth, year, blocks, shared) for q in queries])]


RRF_K = 60  # the usual constant: dampens how much rank 1 beats rank 2
# How deep every list fused with RRF is, whatever k is. A chunk ranked 12th in two lists beats one ranked 1st in
# one list, so a deeper list can change the TOP of the fused result. A fixed depth keeps the app's top 5 (k=5)
# equal to the first 5 of the eval's top 10 (k=10).
FUSION_DEPTH = 20


def rrf_merge(result_lists: list[list[dict]], k: int) -> list[dict]:
    """Reciprocal rank fusion: each chunk scores sum(1 / (RRF_K + rank)) over the lists it appears in."""
    scores: dict[tuple, float] = {}
    chunk_by_key: dict[tuple, dict] = {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            key = (chunk["doc_id"], chunk["chunk_index"])
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            chunk_by_key.setdefault(key, chunk)
    ordered = sorted(scores, key=lambda key: -scores[key])[:k]
    return [{**chunk_by_key[key], "score": round(scores[key], 5)} for key in ordered]


def retrieve_many(
    queries: list[str],
    k: int,
    question: str,
    user_year: str | None = None,
    user_block: str | None = None,
    today: date | None = None,
    block_search: bool = False,
) -> list[dict]:
    """Search with several queries and merge with RRF. The filter is decided from the ORIGINAL question,
    so a rewrite can't change which block is searched. Every query gets a vector and a BM25 search.
    user_year / user_block: the student's own year and block (e.g. 'Year2', 'BlockB'), and today's date
    for "next block"; see filter_for. Pages with no year/block always stay searchable. block_search: see search_lists."""
    year, blocks = filter_for(question, user_year, user_block, today)
    vectors = embed(queries)  # one batch call for all queries
    depth = max(2 * k, FUSION_DEPTH)
    return rrf_merge(search_lists(get_client(), vectors, queries, depth, year, blocks, block_search), k)


class CourseRetriever(BaseRetriever):
    """The course site as a LangChain retriever: retriever.invoke(question) -> the k best chunks as Documents
    (page_content = the chunk text, metadata = page id, title, year/block, score, ...).

    Made per question, with the search queries (rewrite.py) and who is asking. Invoked with the ORIGINAL question:
    it decides the year/block filter, and it is what the reranker scores against. Two steps:
    hybrid search for RERANK_CANDIDATES chunks (retrieve_many), then ColBERT re-sorts them (colbert.py).
    block_search: also search the year/block's own pages (search_lists; config.BLOCK_SEARCH in the pipeline).
    """

    queries: list[str]
    k: int = config.TOP_K
    student: StudentContext | None = None
    block_search: bool = False

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        user_year, user_block, today = (
            (self.student.year, self.student.block, self.student.today) if self.student else (None, None, None))
        year, blocks = filter_for(query, user_year, user_block, today)
        with tracer.start_as_current_span("retrieve") as span:
            pool = max(self.k, config.RERANK_CANDIDATES)  # reranking needs candidates to sort
            chunks = retrieve_many(self.queries, pool, query, user_year, user_block, today, self.block_search)
            record(span, "retriever", output=pages(chunks), candidates=len(chunks),
                   scope=" ".join([year or "", *(blocks or [])]).strip() or "all", block_search=self.block_search)
        with tracer.start_as_current_span("rerank") as span:
            chunks = colbert_rerank(query, chunks)
            record(span, "retriever", output=pages(chunks), reranker=config.COLBERT_MODEL)
        return [Document(page_content=c["text"], metadata={key: v for key, v in c.items() if key != "text"})
                for c in chunks[: self.k]]
