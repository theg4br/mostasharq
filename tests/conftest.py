"""Shared pytest fixtures and lightweight deterministic test doubles."""

from __future__ import annotations

import hashlib
import math
import re
from typing import List, Sequence

import pytest

from app.services.vector_store import VectorStoreService


class FakeEmbeddingService:
    """Fast deterministic 384-dim bag-of-tokens embedding provider for CPU tests.

    Produces high Cosine similarity for shared Arabic/English legal terms
    without downloading the real 470MB HuggingFace model during unit tests.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension
        self.recorded_queries: List[str] = []
        self.recorded_passages: List[str] = []

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, text: str) -> List[float]:
        vec = [0.0] * self._dimension
        tokens = re.findall(r"[\w\u0600-\u06FF]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_query(self, text: str) -> List[float]:
        prefixed = text if text.startswith("query: ") else f"query: {text}"
        self.recorded_queries.append(prefixed)
        return self._encode(text)

    def embed_passages(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            prefixed = t if t.startswith("passage: ") else f"passage: {t}"
            self.recorded_passages.append(prefixed)
            out.append(self._encode(t))
        return out


@pytest.fixture
def fake_embedder() -> FakeEmbeddingService:
    return FakeEmbeddingService(dimension=384)


@pytest.fixture
def memory_vector_store(fake_embedder: FakeEmbeddingService) -> VectorStoreService:
    store = VectorStoreService(
        embedding_service=fake_embedder,
        qdrant_url=":memory:",
    )
    store.ensure_collections()
    return store
