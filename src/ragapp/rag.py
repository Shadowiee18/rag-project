"""The whole pipeline: question (+ who/when, + earlier turns) -> rewrite -> retrieve -> generate -> answer + sources.

Run:  uv run python -m ragapp.rag "whats due this week" --year Year2    (block: from today's date, or --block BlockB)
"""

import argparse
import time
from datetime import date

from ragapp import clock, config
from ragapp.calendar_facts import calendar_facts
from ragapp.generate import generate
from ragapp.neighbours import NeighbourExpander
from ragapp.profile import student_context
from ragapp.retrieve import CourseRetriever
from ragapp.schedule import schedule_passage
from ragapp.rewrite import search_queries, standalone_question
from ragapp.student import StudentContext, describe
from ragapp.tracing import record, setup as setup_tracing, tracer


def answer(
    question: str, k: int = config.TOP_K, student: StudentContext | None = None, retrieve_k: int | None = None,
    history: list[dict] | None = None, on_event=None,
) -> dict:
    """k: chunks the LLM sees. retrieve_k: retrieve more than that (the eval uses 10, to see where pages rank).
    history: earlier turns of the chat, [{"question", "answer"}, ...] oldest first, for follow-up questions.
    on_event(kind, data): for streaming. ("sources", {...}) once the passages are chosen, then ("token", text) for
    each piece of the answer as the model writes it. The full result is returned at the end either way."""
    started = time.perf_counter()
    n = max(k, retrieve_k or 0)
    with tracer.start_as_current_span("answer") as root:
        root.set_attribute("langfuse.trace.name", "answer")
        if student:
            for key, value in (("year", student.year), ("block", student.block), ("today", str(student.today))):
                if value:
                    root.set_attribute(f"langfuse.trace.metadata.{key}", value)
        record(root, input=question, content=True)

        asked = question
        if history:  # a follow-up: make it a question that stands alone first (one LLM call)
            with tracer.start_as_current_span("standalone") as span:
                question = standalone_question(asked, history)
                record(span, output=question, content=True, turns=len(history))
        with tracer.start_as_current_span("rewrite") as span:
            queries = search_queries(question, student)
            record(span, output=queries, content=True, queries=len(queries))
        rewritten_at = time.perf_counter()

        # A LangChain retriever: hybrid search, then ColBERT reranking (one "retrieve" step: one Qdrant query does both)
        documents = CourseRetriever(queries=queries, k=n, student=student).invoke(question)
        chunks = [{**d.metadata, "text": d.page_content} for d in documents]
        context = chunks[:k]  # what the model reads
        if config.NEIGHBOURS:
            with tracer.start_as_current_span("neighbours") as span:  # a LangChain document transformer
                passages = NeighbourExpander(window=config.NEIGHBOURS).transform_documents(documents[:k])
                context = [{**d.metadata, "text": d.page_content} for d in passages]
                record(span, output=[{"doc_id": c["doc_id"], "chunks": c["chunk_indexes"]} for c in context],
                       passages=len(context), characters=sum(len(c["text"]) for c in context))
        if config.SCHEDULE_PASSAGE and student:
            with tracer.start_as_current_span("schedule") as span:  # the block page's plan, read by code
                passage = schedule_passage(question, student)
                record(span, lines=len(passage["text"].splitlines()) if passage else 0)
            if passage:
                context = [passage, *context]  # first: the days asked about, before the searched passages
        retrieved_at = time.perf_counter()

        facts = []
        if config.CALENDAR_FACTS and student:
            with tracer.start_as_current_span("calendar") as span:  # facts from calendar.yaml, not user content
                facts = calendar_facts(question, student)
                record(span, output=facts, facts=len(facts))
        if on_event:
            on_event("sources", {"standalone_question": question, "sources": _sources(context)})
        on_token = (lambda piece: on_event("token", piece)) if on_event else None
        with tracer.start_as_current_span("generate") as span:  # its LLM call is a child step (llm.chat)
            text = generate(question, context, describe(student) if student else "", calendar=facts, on_token=on_token)
            record(span, context_pages=[c["doc_id"] for c in context])
        record(root, output=text, content=True)
        trace_id = format(root.get_span_context().trace_id, "032x") if root.get_span_context().is_valid else None
    finished = time.perf_counter()
    return {
        "question": asked,
        "standalone_question": question,  # what was searched and answered: the question itself without history
        "trace_id": trace_id,  # to look the question up in Langfuse, or attach eval grades to it (None: tracing off)
        "search_query": " || ".join(queries),
        "answer": text,
        "calendar": facts,  # the calendar facts the model saw (CALENDAR_FACTS=1)
        "chunks": chunks,  # ranked, retrieve_k of them
        "context": context,  # the passages the model read, numbered [1], [2], ... in the prompt
        "sources": _sources(context),
        "timing_s": {
            "rewrite": round(rewritten_at - started, 2),
            "retrieve": round(retrieved_at - rewritten_at, 2),  # hybrid search + reranking (+ neighbours)
            "generate": round(finished - retrieved_at, 2),
        },
    }


def _sources(context: list[dict]) -> list[dict]:
    """The passages the model read, numbered as it cites them: [1], [2], ..."""
    return [{"number": n, "doc_id": c["doc_id"], "title": c["title"], "source": c["source"], "score": round(c["score"], 4)}
            for n, c in enumerate(context, start=1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    parser.add_argument("--year", default="", help="e.g. Year2")
    parser.add_argument("--block", default="", help="e.g. BlockB; default: the block the calendar puts today in")
    parser.add_argument("--today", default="", help="YYYY-MM-DD, default: today")
    args = parser.parse_args()
    setup_tracing()

    student = None
    if args.year or args.today:
        today = date.fromisoformat(args.today) if args.today else clock.today()
        student = student_context(args.year, today, args.block) if args.year else StudentContext(today)

    result = answer(" ".join(args.question), student=student)
    print(f"\nQ: {result['question']}")
    if result["search_query"] != result["question"]:
        print(f"   (searched for: {result['search_query']})")
    print(f"\n{result['answer']}\n\nSources:")
    for s in result["sources"]:
        print(f"  [{s['number']}] {s['title']}  ({s['score']})  {s['source']}")
    print(f"\ntiming: {result['timing_s']}")


if __name__ == "__main__":
    main()
