"""Step 1 of building more eval questions: group the corpus, then sample sections from every group.

Nobody reads 5M documents to write questions, so the corpus is grouped and every group gets questions. The unit is a
chunk (a section of a page), not a page: one block page here has 97 chunks, a short page has one, and both would
otherwise get the same single question.
- segment: where the chunk's page lives (year / block, or shared), from metadata;
- topic: k-means on the chunk vectors already in Qdrant (no model, no GPU), so topics that cut across the folders
  ("deadlines", "tools") are covered too.
Quota per segment: a floor, so small segments are never skipped, and the rest in proportion to how many chunks a
segment has; inside a segment, round-robin over its topics, never two chunks next to each other on a page.
Every step is linear in the number of chunks; at millions of chunks the clustering runs on a sample and every chunk
goes to its nearest centre.

The question writer later sees, per sampled chunk, the page title and the section's headings (a table of contents),
never the text: writers who see the text copy its words and write questions that are far too easy.

Run:  uv run python evals/question_groups.py --questions 280
Writes evals/drafts/question_build/groups.json (git-ignored: page ids, titles and headings are course material).
"""

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from groups import page_label
from ragapp import config
from ragapp.ingest import load_corpus
from ragapp.store import get_client

OUT_DIR = Path(__file__).resolve().parent / "drafts" / "question_build"
HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.M)
CODE_FENCE = re.compile(r"^```.*?(?:^```|\Z)", re.M | re.S)  # a "# comment" inside code is not a heading


def headings(text: str, start: int, end: int) -> tuple[list[str], list[str]]:
    """(headings in force where the section starts, outermost first; headings inside the section)."""
    code = [(m.start(), m.end()) for m in CODE_FENCE.finditer(text)]
    stack, inside = [], []
    for m in HEADING.finditer(text, 0, end):
        if any(a <= m.start() < b for a, b in code):
            continue
        name = m.group(2).strip()[:80]
        if m.start() < start:
            level = len(m.group(1))
            stack = [(lvl, n) for lvl, n in stack if lvl < level] + [(level, name)]
        else:
            inside.append(name)
    return [n for _, n in stack], inside


def chunk_vectors() -> list[dict]:
    """Every chunk: page id, chunk number and unit vector, straight from the index."""
    client, rows, offset = get_client(), [], None
    while True:
        points, offset = client.scroll(config.COLLECTION, limit=1000, offset=offset,
                                       with_payload=["doc_id", "chunk_index", "page_type"], with_vectors=True)
        rows += [{"doc_id": p.payload["doc_id"], "chunk_index": p.payload["chunk_index"],
                  "page_type": p.payload.get("page_type", ""), "vector": np.array(p.vector)} for p in points]
        if offset is None:
            return rows


def kmeans(x: np.ndarray, k: int, seed: int = 0, rounds: int = 50) -> np.ndarray:
    """Spherical k-means (cosine similarity) with k-means++ starting centres. Returns a cluster id per row."""
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    centres = [x[rng.integers(len(x))]]
    for _ in range(k - 1):  # k-means++: the next centre is likely far from the ones chosen so far
        distance = np.clip(1 - np.max(x @ np.array(centres).T, axis=1), 0, None)
        centres.append(x[rng.choice(len(x), p=distance**2 / np.sum(distance**2))])
    centres = np.array(centres)
    labels = np.full(len(x), -1)
    for _ in range(rounds):
        new = np.argmax(x @ centres.T, axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            members = x[labels == c]
            if len(members):
                centre = members.mean(axis=0)
                centres[c] = centre / np.linalg.norm(centre)
    return labels


def as_text(value) -> str:
    return " ".join(value) if isinstance(value, list) else (value or "")


def sample(chunks: list[dict], n: int, floor: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_segment = defaultdict(list)
    for c in chunks:
        by_segment[c["segment"]].append(c)
    quota = {s: min(len(cs), floor) for s, cs in by_segment.items()}
    left = n - sum(quota.values())
    room = {s: len(cs) - quota[s] for s, cs in by_segment.items()}
    for s in by_segment:
        quota[s] += min(room[s], math.floor(left * room[s] / (sum(room.values()) or 1)))
    chosen, taken = [], set()
    for s, cs in by_segment.items():
        by_topic = defaultdict(list)
        for c in cs:
            by_topic[c["topic"]].append(c)
        queues = [rng.sample(group, len(group)) for group in by_topic.values()]
        rng.shuffle(queues)
        picked = 0
        while picked < quota[s] and any(queues):
            for queue in queues:
                while queue and picked < quota[s]:
                    c = queue.pop()
                    if {(c["doc_id"], c["chunk_index"] + d) for d in (-1, 1)} & taken:
                        continue  # never two neighbouring sections: they would share their answer text
                    taken.add((c["doc_id"], c["chunk_index"]))
                    chosen.append(c)
                    picked += 1
                    break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=280, help="sections to write one question each for")
    parser.add_argument("--floor", type=int, default=4, help="minimum sections per segment")
    parser.add_argument("--test-share", type=float, default=0.3, help="share of sections for the test split")
    args = parser.parse_args()

    docs = {d.id: d for d in load_corpus()}
    rows = [r for r in chunk_vectors() if r["page_type"] != "template" and r["doc_id"] in docs]
    k = max(2, round(math.sqrt(len(rows) / 2)))  # a common rule of thumb for the number of clusters
    topics = kmeans(np.array([r["vector"] for r in rows]), k)
    step = config.CHUNK_SIZE - config.CHUNK_OVERLAP  # chunk n starts at n * step in the page text
    chunks = []
    for r, t in zip(rows, topics):
        doc = docs[r["doc_id"]]
        start = r["chunk_index"] * step
        in_force, inside = headings(doc.text, start, start + config.CHUNK_SIZE)
        chunks.append({"doc_id": r["doc_id"], "chunk_index": r["chunk_index"], "topic": int(t),
                       "title": doc.metadata.get("title", ""), "headings": in_force, "section_headings": inside,
                       "segment": page_label(as_text(doc.metadata.get("year")), as_text(doc.metadata.get("block")))})
    chosen = sample(chunks, args.questions, args.floor)
    rng = random.Random(1)
    for c in chosen:
        c["split"] = "test" if rng.random() < args.test_share else "dev"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "groups.json").write_text(json.dumps({"k": k, "sample": chosen}, indent=1, ensure_ascii=False),
                                         encoding="utf-8")
    seg_all, seg_pick = Counter(c["segment"] for c in chunks), Counter(c["segment"] for c in chosen)
    print(f"{len(chunks)} chunks of {len({c['doc_id'] for c in chunks})} pages, {k} topics, {len(chosen)} sampled "
          f"({sum(c['split'] == 'dev' for c in chosen)} dev, {sum(c['split'] == 'test' for c in chosen)} test)")
    print("\nsegment: chunks -> sampled")
    for s, n in sorted(seg_all.items()):
        print(f"  {s:<20} {n:>5} -> {seg_pick[s]}")
    top_all, top_pick = Counter(c["topic"] for c in chunks), Counter(c["topic"] for c in chosen)
    covered = sum(top_pick[t] > 0 for t in top_all)
    print(f"\ntopics covered: {covered} of {k}; sampled per topic: min {min(top_pick[t] for t in top_all)}, "
          f"max {max(top_pick.values())}; topics spanning 3+ segments: "
          f"{sum(len({c['segment'] for c in chunks if c['topic'] == t}) >= 3 for t in top_all)}")
    no_heading = sum(not (c["headings"] or c["section_headings"]) for c in chosen)
    print(f"sampled sections without any heading (writer gets only the page title): {no_heading}")


if __name__ == "__main__":
    main()
