"""Indexing time: load pages -> chunk -> three vectors per chunk (meaning, BM25, ColBERT) -> store in Qdrant.

Builds the collection a reindex switches to (build), or updates only the changed pages of the live one (update):
run  uv run python -m ragapp.reindex  or  ... --update  (reindex.py).
"""

import hashlib
import json
import time
from collections import Counter

from ragapp import bm25, colbert, config
from ragapp.chunking import chunk_text
from ragapp.cleaning import clean
from ragapp.documents import load_documents, readable
from ragapp.embed import embed
from ragapp.store import add_chunks, create_collection, delete_chunks_after, delete_pages, page_hashes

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


def page_hash(chunks: list[dict]) -> str:
    """A fingerprint of a page as it would be stored: its chunks' texts and fields. Any change to the page (its text,
    title, year or block) or to how it is chunked changes it; an unchanged page keeps it from build to build."""
    return hashlib.sha256(json.dumps(chunks, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_chunks() -> list[dict]:
    """Split every document into chunks. Each chunk keeps where it came from, and its page's page_hash."""
    chunks = []
    for doc in load_corpus():
        title = doc.metadata.get("title", "")
        header = chunk_header(doc.id, title)
        page = [{
            "doc_id": doc.id,
            "title": title,
            "source": doc.source,
            "section": doc.metadata.get("section", ""),
            "year": label(doc.metadata.get("year", "")),
            "block": label(doc.metadata.get("block", "")),
            "page_type": doc.metadata.get("page_type", ""),
            "chunk_index": index,
            "text": f"{header}\n\n{text}",
        } for index, text in enumerate(chunk_text(doc.text, config.CHUNK_SIZE, config.CHUNK_OVERLAP))]
        digest = page_hash(page)
        chunks.extend({**chunk, "page_hash": digest} for chunk in page)
    return chunks


def store_chunks(client, collection: str, chunks: list[dict], create: bool = False) -> None:
    """Embed the chunks in batches and store each with its three vectors (store.add_chunks), in the given order. With
    `create`, the collection is made first, with the vector sizes of the first batch."""
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]
        dense, words = embed(texts), colbert.vectors(texts)
        if create and start == 0:
            create_collection(client, collection, dense_size=len(dense[0]), colbert_size=len(words[0][0]))
            print(f"vector sizes: {len(dense[0])} (meaning), {len(words[0][0])} per word piece (ColBERT)")
        add_chunks(client, collection, dense, bm25.vectors(texts), words, batch)
        print(f"  embedded {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}", end="\r")


def build(client, collection: str) -> None:
    """Chunk every page and store each chunk with its three vectors in the new collection `collection`."""
    started = time.perf_counter()
    chunks = build_chunks()
    print(f"{len(chunks)} chunks from {config.CORPUS_PATH.name}")
    store_chunks(client, collection, chunks, create=True)
    print(f"\ndone in {time.perf_counter() - started:.0f}s -> collection '{collection}'")


def update(client, collection: str) -> dict[str, int]:
    """Bring the existing collection `collection` up to date with the corpus, embedding only the pages that changed.

    Chunking is cheap and embedding is not, so every page is chunked and its page_hash compared with the one stored on
    its first chunk (store.page_hashes). Then:
    1. pages no longer in the corpus are deleted;
    2. a changed page's chunks past its new length are deleted;
    3. the changed and new pages' chunks are stored. Their point ids do not change (store.point_id), so each overwrites
       its old version in place: search finds the page all the time, for a moment partly old and partly new.
    Each page's first chunk, which holds its hash, is stored after its other chunks. If the update stops halfway, a
    page is either finished or still has its old hash (or none), so running the update again finishes it."""
    started = time.perf_counter()
    chunks = build_chunks()
    new = {chunk["doc_id"]: chunk["page_hash"] for chunk in chunks}
    stored = page_hashes(client, collection)
    gone = sorted(stored.keys() - new.keys())
    changed = {doc_id for doc_id, digest in new.items() if stored.get(doc_id) != digest}
    to_store = sorted((c for c in chunks if c["doc_id"] in changed),
                      key=lambda c: (c["doc_id"], c["chunk_index"] == 0, c["chunk_index"]))
    print(f"{len(new)} pages: {len(changed & stored.keys())} changed, {len(changed - stored.keys())} new, "
          f"{len(gone)} gone, {len(new) - len(changed)} unchanged -> {len(to_store)} chunks to embed")
    delete_pages(client, collection, gone)
    counts = Counter(chunk["doc_id"] for chunk in to_store)
    delete_chunks_after(client, collection, {doc_id: n for doc_id, n in counts.items() if doc_id in stored})
    store_chunks(client, collection, to_store)
    print(f"\ndone in {time.perf_counter() - started:.0f}s -> collection '{collection}'")
    return {"changed": len(changed & stored.keys()), "new": len(changed - stored.keys()), "gone": len(gone),
            "chunks": len(to_store)}
