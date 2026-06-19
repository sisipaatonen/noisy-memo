"""Continuous retrieval over the rolling transcript -> memo items.

On each new transcript chunk, embed the rolling window and query the KB. Emit
top matches as memo items, with a similarity floor (drop weak matches) and a
recency dedup (don't re-post the same snippet within a window). These are the
live-tuning knobs; richer tuning is M4.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from .kb.index import KBIndex


def pretty_source(filename: str) -> str:
    """Readable provenance label: 'ai_safety_and_alignment.md' -> 'ai safety and alignment'."""
    stem = os.path.splitext(filename)[0]
    return stem.replace("_", " ").replace("-", " ").strip() or filename


@dataclass
class MemoItem:
    text: str
    source: str        # original filename (precise provenance)
    label: str         # readable label for display
    score: float


class MemoEngine:
    def __init__(self, kb: KBIndex, k: int = 3, min_score: float = 0.45,
                 dedup_seconds: float = 30.0):
        self._kb = kb
        self._k = k
        self._min_score = min_score
        self._dedup_seconds = dedup_seconds
        self._last_shown: dict[tuple[str, int], float] = {}  # (source, index) -> time

    def update(self, window_text: str, now: float | None = None) -> list[MemoItem]:
        """Return memo items that are new enough to show for the current window."""
        if not window_text.strip():
            return []
        now = time.monotonic() if now is None else now
        out: list[MemoItem] = []
        for chunk, score in self._kb.query(window_text, k=self._k):
            if score < self._min_score:
                continue
            key = (chunk.source, chunk.index)
            if now - self._last_shown.get(key, float("-inf")) < self._dedup_seconds:
                continue
            self._last_shown[key] = now
            out.append(MemoItem(chunk.text, chunk.source, pretty_source(chunk.source), score))
        return out
