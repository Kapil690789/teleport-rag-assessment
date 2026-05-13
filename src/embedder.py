"""
src/embedder.py
Wraps Gemini embedding model — mocks vertexai textembedding-gecko behaviour.
"""
from __future__ import annotations

import time
import logging
from typing import Protocol, runtime_checkable

import hashlib
import numpy as np
import google.generativeai as genai

from .config import settings

logger = logging.getLogger(__name__)


# Interface for embedding models

@runtime_checkable
class EmbedderProtocol(Protocol):
    def embed(self, text: str) -> list[float]: ...
    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


# Mock implementation for local testing

class MockEmbedder:
    """
    Simulates text-embedding-gecko locally using hashing.
    Satisfies the 'local library / simple NumPy implementation' requirement.
    """

    def __init__(self, dimension: int = 768) -> None:
        self._dim = dimension
        logger.info("MockEmbedder initialised (Dimension: %d)", self._dim)

    def embed(self, text: str) -> list[float]:
        """Generate a deterministic pseudo-random vector for a given text."""
        # Use SHA-256 to seed the random generator so same text = same vector
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        vector = rng.standard_normal(self._dim).tolist()
        return vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


# Gemini API implementation

class GeminiEmbedder:
    """
    Wraps Google's Gemini embedding API.
    Simulates vertexai.language_models.TextEmbeddingModel.get_embeddings()
    """

    _TASK_TYPE_DOC = "RETRIEVAL_DOCUMENT"
    _TASK_TYPE_QUERY = "RETRIEVAL_QUERY"
    _RETRY_ATTEMPTS = 3
    _RETRY_DELAY = 2  # seconds

    def __init__(self) -> None:
        if settings.use_mock or not settings.gemini_api_key:
            self._mock = MockEmbedder(settings.embedding_dim)
            logger.warning("GeminiEmbedder running in MOCK mode (local hashing)")
        else:
            self._mock = None
            genai.configure(api_key=settings.gemini_api_key)
            self._model_name = settings.embedding_model
            logger.info("GeminiEmbedder initialised with model: %s", self._model_name)

    def embed(self, text: str, task_type: str = _TASK_TYPE_QUERY) -> list[float]:
        """Embed a single text string with retry logic or mock."""
        if self._mock:
            return self._mock.embed(text)
        return self._embed_with_retry(text, task_type)

    def embed_batch(
        self,
        texts: list[str],
        task_type: str = _TASK_TYPE_DOC,
    ) -> list[list[float]]:
        """Embed a list of texts. Returns list of embedding vectors."""
        if self._mock:
            return self._mock.embed_batch(texts)

        embeddings = []
        for i, text in enumerate(texts):
            logger.debug("Embedding document %d/%d", i + 1, len(texts))
            embeddings.append(self._embed_with_retry(text, task_type))
            time.sleep(0.1)  # gentle rate-limit buffer
        return embeddings

    # Private helpers

    def _embed_with_retry(self, text: str, task_type: str) -> list[float]:
        last_error: Exception | None = None
        for attempt in range(1, self._RETRY_ATTEMPTS + 1):
            try:
                result = genai.embed_content(
                    model=f"models/{self._model_name}",
                    content=text,
                    task_type=task_type,
                )
                return result["embedding"]
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Embedding attempt %d failed: %s — retrying in %ds",
                    attempt, exc, self._RETRY_DELAY,
                )
                time.sleep(self._RETRY_DELAY)
        raise RuntimeError(
            f"Embedding failed after {self._RETRY_ATTEMPTS} attempts"
        ) from last_error
