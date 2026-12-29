"""Vector stores behind a single interface.

Vectors are stored L2-normalised, so cosine similarity is a dot product
(inner product). FAISS is used when installed; otherwise a small NumPy
in-memory store provides identical behaviour.
"""

from __future__ import annotations

import os

import numpy as np

from app.chunking import Chunk


class BaseVectorStore:
    """Common interface for vector stores."""

    name = "base"

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        raise NotImplementedError

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, Chunk]]:
        """Return up to ``k`` (score, chunk) pairs, best first."""
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class InMemoryCosineStore(BaseVectorStore):
    """Brute-force cosine similarity over a NumPy matrix."""

    name = "in-memory-cosine"

    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None
        self._chunks: list[Chunk] = []

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if self._vectors is None:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, Chunk]]:
        if self._vectors is None or not self._chunks:
            return []
        scores = self._vectors @ np.asarray(query_vector, dtype=np.float32).ravel()
        order = np.argsort(-scores)[:k]
        return [(float(scores[i]), self._chunks[i]) for i in order]

    def __len__(self) -> int:
        return len(self._chunks)


class FaissStore(BaseVectorStore):
    """FAISS inner-product index over normalised vectors."""

    name = "faiss"

    def __init__(self) -> None:
        import faiss

        self._faiss = faiss
        self._index = None
        self._chunks: list[Chunk] = []

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if self._index is None:
            self._index = self._faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, Chunk]]:
        if self._index is None or not self._chunks:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, idx = self._index.search(q, min(k, len(self._chunks)))
        return [
            (float(scores[0][j]), self._chunks[i])
            for j, i in enumerate(idx[0])
            if i >= 0
        ]

    def __len__(self) -> int:
        return len(self._chunks)


def get_store(preference: str | None = None) -> BaseVectorStore:
    """Return a vector store, preferring FAISS when available."""
    choice = (preference or os.environ.get("RAG_STORE") or "auto").lower()
    if choice in ("memory", "in-memory"):
        return InMemoryCosineStore()
    if choice == "faiss":
        return FaissStore()
    try:
        return FaissStore()
    except Exception:
        return InMemoryCosineStore()
