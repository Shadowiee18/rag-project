"""Fixed-size character chunking with overlap: what the index uses (CHUNK_SIZE / CHUNK_OVERLAP in config.py).

It cuts mid-sentence and ignores headings. Adding the heading path to each chunk's header was measured in Phase 3
and not adopted (evals/README.md); splitting at headings has not been tried.
"""


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be at least 1 and overlap must be between 0 and chunk_size - 1")
    if not text:
        return []

    chunks = []
    stop = max(len(text) - overlap, 1)
    for i in range(0, stop, chunk_size - overlap):
        chunks.append(text[i : i + chunk_size])
    return chunks
