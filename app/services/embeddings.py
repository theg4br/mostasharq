"""CPU-first embedding service wrapping intfloat/multilingual-e5-small."""

from __future__ import annotations

import logging
from typing import List, Protocol, Sequence

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers (real E5 model or test double)."""

    @property
    def dimension(self) -> int:
        """Return vector dimensionality."""
        ...

    def embed_query(self, text: str) -> List[float]:
        """Embed a single search query with the E5 'query: ' prefix."""
        ...

    def embed_passages(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        """Embed one or more document passages with the E5 'passage: ' prefix."""
        ...


class E5EmbeddingService:
    """Lazy-loaded CPU wrapper for intfloat/multilingual-e5-small (384-dim)."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        dimension: int = 384,
        device: str = "cpu",
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._device = device
        self._model = None

    @property
    def dimension(self) -> int:
        return self._dimension

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading embedding model '%s' on device '%s'",
                self._model_name,
                self._device,
            )
            self._model = SentenceTransformer(self._model_name, device=self._device)
        return self._model

    @staticmethod
    def _prefix_query(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("query: "):
            return stripped
        return f"query: {stripped}"

    @staticmethod
    def _prefix_passage(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("passage: "):
            return stripped
        return f"passage: {stripped}"

    def warmup(self) -> None:
        """Pre-load the embedding model into CPU RAM at startup to eliminate first-request latency."""
        self._load_model()

    def embed_query(self, text: str) -> List[float]:
        model = self._load_model()
        prefixed = self._prefix_query(text)
        vector = model.encode(
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()

    def embed_passages(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> List[List[float]]:
        if not texts:
            return []
        model = self._load_model()
        prefixed = [self._prefix_passage(t) for t in texts]
        vectors = model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]
