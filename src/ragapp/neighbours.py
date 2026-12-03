"""Neighbour chunks: each chunk the model sees grows into a passage with the chunks next to it on the same page.

An answer often runs over two or three chunks that sit next to each other on a page. "Small-to-big" retrieval
searches with small pieces and lets the model read bigger ones. LangChain's ParentDocumentRetriever does that with a
second index of big chunks; here the neighbours are looked up by page id and chunk number in the same collection
(two payload indexes, store.create_payload_indexes), so nothing is re-indexed and the search itself is unchanged.
"""

import time
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from langchain_core.documents import BaseDocumentTransformer, Document
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from ragapp import config
from ragapp.store import get_client


def split_header(text: str) -> tuple[str, str]:
    """A stored chunk is 'Year 2 · Block B · title' + a blank line + the page text (ingest.build_chunks)."""
    header, _, body = text.partition("\n\n")
    return header, body


def runs(indexes: list[int]) -> list[list[int]]:
    """[3, 4, 5, 9, 10] -> [[3, 4, 5], [9, 10]]: chunk numbers that follow each other form one passage."""
    out: list[list[int]] = []
    for i in sorted(indexes):
        if out and i == out[-1][-1] + 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def fetch_texts(wanted: dict[str, set[int]]) -> dict[tuple[str, int], str]:
    """One Qdrant query for all wanted (page, chunk number) pairs: {(doc_id, chunk_index): text}."""
    per_page = [Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                             FieldCondition(key="chunk_index", match=MatchAny(any=sorted(indexes)))])
                for doc_id, indexes in wanted.items()]
    points, _ = get_client().scroll(
        collection_name=config.COLLECTION,
        scroll_filter=Filter(should=per_page),
        limit=sum(len(indexes) for indexes in wanted.values()),
        with_payload=["doc_id", "chunk_index", "text"],
        with_vectors=False,
    )
    return {(p.payload["doc_id"], p.payload["chunk_index"]): p.payload["text"] for p in points}


SCROLL_BATCH = 100  # chunks per Qdrant request when reading a whole page
VERSION_SECONDS = 60  # how long live_collection() and page_text() trust their answer: a reindex is seen within this

_version = {"at": float("-inf"), "name": ""}


def live_collection() -> str:
    """The collection COLLECTION points at now. It is an alias, and every reindex builds a new collection and points
    the alias at it (reindex.py); before the first reindex it is a plain collection, and this is its own name.
    Asked again at most every VERSION_SECONDS: one cheap request a minute, not one per question."""
    now = time.monotonic()
    if now - _version["at"] > VERSION_SECONDS:
        live = {a.alias_name: a.collection_name for a in get_client().get_aliases().aliases}
        _version.update(at=now, name=live.get(config.COLLECTION, config.COLLECTION))
    return _version["name"]


def page_text(doc_id: str) -> str:
    """A whole page as ingest chunked it (after cleaning), read back from its chunks in the index; '' if the page is
    not indexed. Kept per collection version and for at most VERSION_SECONDS: the student line needs the block page
    for every question in a teaching week, so it is read from Qdrant about once a minute, not per question. A reindex
    (a new collection) or an update of the page in place (reindex --update) is served within that minute."""
    return _page_text(live_collection(), doc_id, int(time.monotonic() // VERSION_SECONDS))


@lru_cache(maxsize=64)  # the pages asked for are the block pages: about 20
def _page_text(collection: str, doc_id: str, minute: int) -> str:
    """Chunks overlap by exactly CHUNK_OVERLAP characters (chunking.chunk_text), so the first body plus every later
    body without its first CHUNK_OVERLAP characters is the page text again."""
    points, offset = [], None
    while True:
        batch, offset = get_client().scroll(
            collection_name=collection,
            scroll_filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
            limit=SCROLL_BATCH,
            offset=offset,
            with_payload=["chunk_index", "text"],
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break
    bodies = [split_header(p.payload["text"])[1] for p in sorted(points, key=lambda p: p.payload["chunk_index"])]
    return "".join([bodies[0], *(body[config.CHUNK_OVERLAP:] for body in bodies[1:])]) if bodies else ""


class NeighbourExpander(BaseDocumentTransformer):
    """LangChain document transformer: ranked chunks in, passages out.

    Every chunk gets the `window` chunks before and after it on its page. Chunks that end up next to each other on
    one page merge into one passage, with the chunk overlap cut so no text repeats. Passages keep the order of their
    best-ranked chunk, so there are never more passages than chunks and the [1], [2] citations still work.
    """

    def __init__(self, window: int = 1, overlap: int = config.CHUNK_OVERLAP):
        self.window, self.overlap = window, overlap

    def transform_documents(self, documents: Sequence[Document], **kwargs: Any) -> list[Document]:
        if self.window < 1 or not documents:
            return list(documents)
        wanted: dict[str, set[int]] = {}
        for d in documents:
            i = d.metadata["chunk_index"]
            wanted.setdefault(d.metadata["doc_id"], set()).update(range(max(i - self.window, 0), i + self.window + 1))
        texts = fetch_texts(wanted)  # neighbours past the end of a page simply are not found
        texts.update({(d.metadata["doc_id"], d.metadata["chunk_index"]): d.page_content for d in documents})

        passages = []  # (rank of the best chunk in it, passage)
        for doc_id in wanted:
            for run in runs([i for (page, i) in texts if page == doc_id]):
                rank, best = next((r, d) for r, d in enumerate(documents)
                                  if d.metadata["doc_id"] == doc_id and d.metadata["chunk_index"] in run)
                header, body = split_header(texts[(doc_id, run[0])])
                body += "".join(split_header(texts[(doc_id, i)])[1][self.overlap:] for i in run[1:])
                passages.append((rank, Document(page_content=f"{header}\n\n{body}",
                                                metadata={**best.metadata, "chunk_indexes": run})))
        return [passage for _, passage in sorted(passages, key=lambda pair: pair[0])]
