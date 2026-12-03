"""Query time, step 1: find the chunks most similar to the question."""

import re
from datetime import date

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from ragapp import bm25, clock, colbert, config
from ragapp.embed import embed
from ragapp.resolver import block_ref_in_question, resolve_block, segments_for
from ragapp.store import get_client, search
from ragapp.student import StudentContext
from ragapp.tracing import pages, record, tracer

ORDINALS = {"first": "1", "second": "2", "third": "3"}


def year_block_in_question(question: str) -> tuple[list[str], list[str]]:
    """Find ALL years and blocks the question names, in the site's folder format (years in the order named).

    'Year 2 Block B ...'        -> (['Year2'], ['BlockB'])
    'Block A and Block B ...'   -> ([], ['BlockA', 'BlockB'])   (a question can name several blocks)
    'Year 1 vs Year 2'          -> (['Year1', 'Year2'], [])     (or several years)
    'first-year ...'            -> (['Year1'], [])
    'Y2B'                       -> (['Year2'], ['BlockB'])
    """
    q = question.lower()
    years, blocks = [], set()
    for m in re.finditer(r"\by(?P<short>[123])(?P<letter>[a-d])\b"  # Y2B
                         r"|\byear\s*(?P<number>[123])\b"  # Year 2
                         r"|\b(?P<ordinal>first|second|third)[\s-]year\b", q):  # second-year
        year = f"Year{m['short'] or m['number'] or ORDINALS[m['ordinal']]}"
        if year not in years:
            years.append(year)
        if m["letter"]:
            blocks.add(f"Block{m['letter'].upper()}")
    blocks.update(f"Block{letter.upper()}" for letter in re.findall(r"\bblock\s*([a-d])\b", q))
    blocks.update(f"Semester{n}" for n in re.findall(r"\bsemester\s*([12])\b", q))
    return years, sorted(blocks)


def filter_for(
    question: str, user_year: str | None, user_block: str | None, today: date | None = None
) -> tuple[str | None, list[str] | None]:
    """Year/block to filter on, in this order:
    1. the year/block the question names ("Year 1 Block C"; a block letter alone takes the student's year,
       because every year has a Block B);
    2. "next / last block" or "next / last semester" in the question, resolved from the student's block and the
       calendar (after Year 1 Block D comes Year 2 Block A; with nothing before or after, the whole year);
    3. the student's own year and block.
    A question that names several years ("Year 1 vs Year 2") is searched in all of them: no filter.
    Block names are mapped to the folders the year uses (Year 3: semesters)."""
    named_years, named_blocks = year_block_in_question(question)
    if len(named_years) > 1:
        return None, None
    named_year = named_years[0] if named_years else ""
    relative = block_ref_in_question(question)
    if named_year or named_blocks:
        year = named_year or user_year
        return (year, segments_for(year, named_blocks)) if year else (None, None)
    if not user_year:
        return None, None
    if relative:
        target = resolve_block(relative, today or clock.today(), user_year, user_block or "")
        return (target.year, list(target.blocks)) if target else (user_year, None)
    own = segments_for(user_year, [user_block]) if user_block else None
    return user_year, own


def hybrid_search(question: str, queries: list[str], k: int, pool: int, year: str | None = None,
                  blocks: list[str] | None = None) -> list[dict]:
    """The k best chunks, from one Qdrant query (store.search): a meaning and a BM25 search per query, merged with
    RRF into `pool` candidates, which ColBERT re-sorts by how well they match the ORIGINAL question. All over the
    year/block filter (filter_for, decided from the original question, so a rewrite can't change which block is
    searched). Pages with no year/block always stay searchable."""
    keywords = [vector for vector in map(bm25.query_vector, queries) if vector is not None]
    dense = embed(queries, timeout=config.QUESTION_EMBED_TIMEOUT)
    return search(get_client(), dense, keywords, colbert.query_vectors(question), k, pool, year, blocks)


class CourseRetriever(BaseRetriever):
    """The course site as a LangChain retriever: retriever.invoke(question) -> the k best chunks as Documents
    (page_content = the chunk text, metadata = page id, title, year/block, score, ...).

    Made per question, with the search queries (rewrite.py) and who is asking. Invoked with the ORIGINAL question:
    it decides the year/block filter, and it is what the reranker scores against. One Qdrant query does both steps:
    hybrid search for RERANK_CANDIDATES chunks, then ColBERT re-sorts them (hybrid_search).
    """

    queries: list[str]
    k: int = config.TOP_K
    student: StudentContext | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        user_year, user_block, today = (
            (self.student.year, self.student.block, self.student.today) if self.student else (None, None, None))
        year, blocks = filter_for(query, user_year, user_block, today)
        with tracer.start_as_current_span("retrieve") as span:
            # Reranking needs candidates to sort. The fixed pool also keeps the app's top 5 (k=5) equal to the first
            # 5 of the eval's top 10 (k=10): both fuse and rerank the same candidates (while k <= RERANK_CANDIDATES).
            # A deeper search would change the TOP of the fused result: a chunk 12th in two lists beats one 1st in one.
            pool = max(self.k, config.RERANK_CANDIDATES)
            chunks = hybrid_search(query, self.queries, self.k, pool, year, blocks)
            record(span, "retriever", output=pages(chunks), candidates=pool, reranker=config.COLBERT_MODEL,
                   scope=" ".join([year or "", *(blocks or [])]).strip() or "all")
        return [Document(page_content=c["text"], metadata={key: v for key, v in c.items() if key != "text"})
                for c in chunks]
