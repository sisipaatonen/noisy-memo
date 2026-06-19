"""Embeddings + brute-force cosine retrieval over a small per-meeting KB.

Uses fastembed (onnxruntime, no PyTorch) with bge-small-en-v1.5. The KB is small
(a folder of prep notes), so a plain normalized matrix + dot product is instant
and avoids a FAISS dependency. bge is asymmetric: passages embedded plain,
queries embedded with the retrieval instruction prefix.
"""
from __future__ import annotations

import numpy as np
from fastembed import TextEmbedding

from .chunk import Chunk

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


class KBIndex:
    def __init__(self, model_name: str = EMBED_MODEL):
        self._model = TextEmbedding(model_name)
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None  # (N, dim), L2-normalized

    def _embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts)), dtype=np.float32)

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._vectors = _normalize(self._embed([c.text for c in chunks])) if chunks else None

    def query(self, text: str, k: int = 3) -> list[tuple[Chunk, float]]:
        if self._vectors is None:
            return []
        q = _normalize(self._embed([QUERY_PREFIX + text]))[0]
        scores = self._vectors @ q          # cosine: both sides normalized
        top = np.argsort(-scores)[:k]
        return [(self._chunks[i], float(scores[i])) for i in top]
