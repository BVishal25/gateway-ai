"""Local embedding generator using fastembed (BAAI/bge-small-en-v1.5) as a cached singleton."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import structlog
from fastembed import TextEmbedding

from app.config import get_settings

logger = structlog.get_logger(__name__)


class EmbeddingService:
    """Thread-safe local embedding singleton producing L2-normalized float32 vectors."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> TextEmbedding:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("loading_embedding_model", model_name=self.model_name)
                    self._model = TextEmbedding(model_name=self.model_name)
                    logger.info("embedding_model_loaded", model_name=self.model_name)
        return self._model

    def warmup(self) -> None:
        """Eagerly load the ONNX embedding model and run a tiny warmup inference."""
        _ = self.embed_sync("warmup")

    def embed_sync(self, text: str) -> np.ndarray:
        """Embed a single text string into a normalized float32 numpy vector."""
        model = self._ensure_model()
        vec = next(model.embed([text]))
        arr = np.asarray(vec, dtype=np.float32)
        return normalize_vector(arr)

    def embed_batch_sync(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of texts into an (N, D) normalized float32 numpy array."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._ensure_model()
        vectors = list(model.embed(list(texts)))
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (arr / norms).astype(np.float32)

    async def embed(self, text: str) -> np.ndarray:
        """Async wrapper around embed_sync to keep the event loop non-blocking."""
        return await asyncio.to_thread(self.embed_sync, text)

    async def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Async wrapper around embed_batch_sync."""
        return await asyncio.to_thread(self.embed_batch_sync, texts)


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 copy of vector."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


@lru_cache(maxsize=4)
def get_embedding_service(model_name: str | None = None) -> EmbeddingService:
    """Return a cached EmbeddingService singleton."""
    resolved = model_name or get_settings().embedding_model
    return EmbeddingService(model_name=resolved)
