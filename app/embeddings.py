"""Text embeddings behind a single interface.

Two implementations:

* :class:`SentenceTransformerEmbedder` - dense neural embeddings using
  ``all-MiniLM-L6-v2`` (used automatically when sentence-transformers is
  installed and the model can be loaded).
* :class:`TfidfEmbedder` - a dependency-light TF-IDF embedder built on
  NumPy. It always works offline and is the fallback when the neural
  model is unavailable.

Both return L2-normalised float32 vectors so cosine similarity is a dot
product.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BaseEmbedder:
    """Common interface for embedders."""

    name = "base"

    def fit(self, texts: list[str]) -> None:
        """Fit any corpus statistics (no-op for pretrained models)."""

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class TfidfEmbedder(BaseEmbedder):
    """TF-IDF embeddings with sublinear term frequency."""

    name = "tfidf"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None

    def fit(self, texts: list[str]) -> None:
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        self._vocab = {tok: i for i, tok in enumerate(sorted(df))}
        n = max(len(texts), 1)
        self._idf = np.array(
            [math.log((1 + n) / (1 + df[tok])) + 1.0 for tok in self._vocab],
            dtype=np.float32,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._idf is None:
            self.fit(texts)
        assert self._idf is not None
        out = np.zeros((len(texts), len(self._vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(
                tok for tok in tokenize(text) if tok in self._vocab
            )
            for tok, count in counts.items():
                tf = 1.0 + math.log(count)
                out[row, self._vocab[tok]] = tf * self._idf[self._vocab[tok]]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder(BaseEmbedder):
    """Dense embeddings via sentence-transformers (all-MiniLM-L6-v2)."""

    name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


def get_embedder(preference: str | None = None) -> BaseEmbedder:
    """Return an embedder, auto-selecting the best available backend.

    ``preference`` (or the ``RAG_EMBEDDER`` environment variable) can be
    ``"tfidf"`` or ``"sentence-transformers"`` to force a backend, or
    ``"auto"`` (default) to try the neural model first and fall back to
    TF-IDF if it cannot be loaded.
    """
    choice = (preference or os.environ.get("RAG_EMBEDDER") or "auto").lower()
    if choice == "tfidf":
        return TfidfEmbedder()
    if choice in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder()
    # auto
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return TfidfEmbedder()
