"""Embedding providers for the SVC-11 RAG pipeline (Day 10).

Design principles:
- Zero model downloads or heavy imports happen at module import time.
- Production deployments can use ``SentenceTransformerEmbeddings``
  (default: ``sentence-transformers/all-MiniLM-L6-v2``) when installed.
- Automated tests and offline environments use ``DeterministicHashEmbeddings``,
  a clearly identified deterministic local feature-hashing embedder that produces
  L2-normalized float32 vectors with no network access or API key required.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol, runtime_checkable

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_HASH_DIM = 384

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "may", "must", "of", "on", "or", "that", "the", "this", "to",
        "was", "were", "will", "with",
    }
)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by all embedding providers."""

    model_name: str
    dimension: int
    is_deterministic_test_double: bool

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an (N, dimension) float32 L2-normalized embedding matrix."""

    def embed_query(self, text: str) -> np.ndarray:
        """Return a (dimension,) float32 L2-normalized query embedding vector."""


def _tokenize(text: str) -> list[str]:
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class DeterministicHashEmbeddings:
    """Deterministic local feature-hashing embedder for offline tests & demos.

    Clearly marked with ``is_deterministic_test_double = True`` so it is never
    mistaken for a live neural embedding model.
    """

    def __init__(self, dimension: int = DEFAULT_HASH_DIM) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be a positive integer.")
        self.dimension = dimension
        self.model_name = f"deterministic-hash-{dimension}d"
        self.is_deterministic_test_double = True

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for token in _tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dimension
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            # Lightly boost exact unigrams over bigrams for crisp policy matching
            weight = 1.2 if "_" not in token else 0.7
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)


class SentenceTransformerEmbeddings:
    """Lazy wrapper around ``sentence-transformers`` models."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.is_deterministic_test_double = False
        self._model = None
        self._dimension: int | None = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "The 'sentence-transformers' package is not installed. "
                    "Install it to use neural embeddings or use DeterministicHashEmbeddings."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
            self._dimension = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load()
        return int(self._dimension or 0)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._load()
        vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._load()
        vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
        return np.asarray(vec, dtype=np.float32)


def get_embedding_provider(
    model_name: str | None = None,
    *,
    use_deterministic: bool | None = None,
) -> EmbeddingProvider:
    """Resolve the configured embedding provider without downloading at import time."""
    env_mode = os.getenv("RAG_EMBEDDING_MODE", "").strip().lower()
    if use_deterministic is True or env_mode == "deterministic":
        return DeterministicHashEmbeddings()

    selected_model = (model_name or os.getenv("RAG_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
    if use_deterministic is False or env_mode == "sentence_transformers":
        return SentenceTransformerEmbeddings(model_name=selected_model)

    # Auto mode: use sentence-transformers if installed, otherwise clearly use deterministic local embedder.
    try:
        import sentence_transformers  # noqa: F401
        return SentenceTransformerEmbeddings(model_name=selected_model)
    except ImportError:
        return DeterministicHashEmbeddings()


__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_HASH_DIM",
    "DeterministicHashEmbeddings",
    "EmbeddingProvider",
    "SentenceTransformerEmbeddings",
    "get_embedding_provider",
]
