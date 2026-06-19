"""Chunk documents into overlapping passages for retrieval.

Word-window chunking (words as a cheap token proxy): ~250-word passages with
~15% overlap so a fact near a boundary still lands whole in some chunk. Each
chunk keeps its source filename for provenance in the memo.
"""
from __future__ import annotations

from dataclasses import dataclass

WORDS_PER_CHUNK = 250     # ~300-350 tokens
OVERLAP_WORDS = 38        # ~15% overlap


@dataclass
class Chunk:
    text: str
    source: str           # filename it came from
    index: int            # position within that source


def chunk_text(text: str, source: str) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    step = max(1, WORDS_PER_CHUNK - OVERLAP_WORDS)
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start:start + WORDS_PER_CHUNK]
        chunks.append(Chunk(" ".join(window), source, i))
        if start + WORDS_PER_CHUNK >= len(words):
            break  # this window reached the end; no redundant tail chunk
    return chunks


def chunk_docs(docs: list[tuple[str, str]]) -> list[Chunk]:
    out: list[Chunk] = []
    for source, text in docs:
        out.extend(chunk_text(text, source))
    return out
