"""In-memory rolling transcript buffer.

Keeps the last ~N seconds of speech and can return slices of different lengths:
a short recent window for KB retrieval (precision) and a longer window for the
LLM assist (conversation context). Never persisted; dropped on exit.
"""
from __future__ import annotations

import time
from collections import deque


class Transcript:
    def __init__(self, keep_seconds: float = 120.0):
        self._keep = keep_seconds
        self._items: deque[tuple[float, str]] = deque()  # (timestamp, text)

    def add(self, text: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._items.append((now, text))
        cutoff = now - self._keep
        while self._items and self._items[0][0] < cutoff:
            self._items.popleft()

    def text(self, seconds: float | None = None) -> str:
        """Concatenated transcript over the last `seconds` of speech (all if None).

        Measured back from the most recent utterance, so silence gaps don't shrink
        the window.
        """
        if not self._items:
            return ""
        if seconds is None:
            return " ".join(t for _, t in self._items)
        cutoff = self._items[-1][0] - seconds
        return " ".join(t for ts, t in self._items if ts >= cutoff)
