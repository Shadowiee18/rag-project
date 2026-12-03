"""Indexing time: load pages -> chunk -> three vectors per chunk (meaning, BM25, ColBERT) -> store in Qdrant.

Builds the collection a reindex switches to: run  uv run python -m ragapp.reindex  (reindex.py).
"""

import time

from ragapp import bm25, colbert, config
from ragapp.chunking import chunk_text
from ragapp.cleaning import clean
from ragapp.documents import load_documents, readable
from ragapp.embed import embed
from ragapp.store import add_chunks, create_collection

BATCH_SIZE = 32


def chunk_header(doc_id: str, title: str) -> str:
    """Breadcrumb from the page's path: 'Year2/BlockB/Weekly Tasks' -> 'Year 2 · Block B · Weekly Tasks'."""
    folders = [readable(part) for part in doc_id.split("/")[:-1]]
    return " · ".join(folders + [title or doc_id])


def label(value: str) -> str | list[str]:
    """'BlockA BlockB' (a merged duplicate, see cleaning.py) -> ['BlockA', 'BlockB'].
    Qdrant's MatchAny filter matches a list field if any of its values matches."""
    return value.split() if " " in value else value


def load_corpus():
    docs = load_documents(config.CORPUS_PATH)
    report = clean(docs)
    print(f"cleaning: kept {len(report.kept)} of {len(docs)} pages "
          f"({len(report.dropped_short)} near-empty, {len(report.duplicate_of)} duplicate copies merged, "
          f"{len(report.templates)} tagged template)")
    return report.kept


def build_chunks() -> list[dict]:
    """Split every document into chunks. Each chunk keeps where it came from."""
    chunks = []
    for doc in load_corpus():
        title = doc.metadata.get("title", "")
        header = chunk_header(doc.id, title)
        for index, text in enumerate(chunk_text(doc.text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            chunks.append({
                "doc_id": doc.id,
                "title": title,
                "source": doc.source,
                "section": doc.metadata.get("section", ""),
                "year": label(doc.metadata.get("year", "")),
                "block": label(doc.metadata.get("block", "")),
                "page_type": doc.metadata.get("page_type", ""),
                "chunk_index": index,
                "text": f"{header}\n\n{text}",
            })
    return chunks


def build(client, collection: str) -> None:
    """Chunk every page and store each chunk with its three vectors in the new collection `collection` (point ids
    0, 1, 2, ... in chunk order)."""
    started = time.perf_counter()
    chunks = build_chunks()
    print(f"{len(chunks)} chunks from {config.CORPUS_PATH.name}")
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]
        dense, words = embed(texts), colbert.vectors(texts)
        if start == 0:
            create_collection(client, collection, dense_size=len(dense[0]), colbert_size=len(words[0][0]))
            print(f"vector sizes: {len(dense[0])} (meaning), {len(words[0][0])} per word piece (ColBERT)")
        add_chunks(client, collection, start, dense, bm25.vectors(texts), words, batch)
        print(f"  embedded {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}", end="\r")
    print(f"\ndone in {time.perf_counter() - started:.0f}s -> collection '{collection}'")
