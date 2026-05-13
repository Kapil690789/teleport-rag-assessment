"""
src/retriever.py
Strategy A  — Raw Vector Search (direct embedding similarity)
Strategy B  — AI-Enhanced Retrieval (query expansion → embedding → search)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .embedder import GeminiEmbedder, EmbedderProtocol
from .vector_store import MongoVectorStore
from .query_expander import GeminiQueryExpander, QueryExpanderProtocol

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    strategy: str                        # "A" or "B"
    original_query: str
    searched_query: str                  # may differ in Strategy B
    results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "original_query": self.original_query,
            "searched_query": self.searched_query,
            "results": [
                {
                    "rank": i + 1,
                    "chunk_id": r.get("chunk_id"),
                    "score": round(r.get("score", 0), 4),
                    "text_preview": r.get("text", "")[:120] + "...",
                }
                for i, r in enumerate(self.results)
            ],
        }


class RAGRetriever:
    """
    Provides both retrieval strategies against the same vector store.

    Usage:
        retriever = RAGRetriever()
        result_a = retriever.strategy_a("How does the system handle peak load?")
        result_b = retriever.strategy_b("How does the system handle peak load?")
    """

    def __init__(
        self,
        embedder: EmbedderProtocol | None = None,
        store: MongoVectorStore | None = None,
        expander: QueryExpanderProtocol | None = None,
    ) -> None:
        # Dependency injection → makes unit testing easy (pass mocks)
        self._embedder = embedder or GeminiEmbedder()
        self._store = store or MongoVectorStore()
        self._expander = expander or GeminiQueryExpander()

    # ── Strategy A: Raw Vector Search ────────────────────────────────────────

    def strategy_a(self, query: str) -> RetrievalResult:
        """
        Embed the user query as-is, then run cosine similarity search.
        Simple, fast, no LLM call for query processing.
        """
        logger.info("[Strategy A] Query: %s", query)
        vector = self._embedder.embed(query)
        results = self._store.similarity_search(vector)
        return RetrievalResult(
            strategy="A",
            original_query=query,
            searched_query=query,
            results=results,
        )

    # ── Strategy B: AI-Enhanced Retrieval ───────────────────────────────────

    def strategy_b(self, query: str) -> RetrievalResult:
        """
        1. Use Gemini to rewrite/expand the query.
        2. Embed the expanded query.
        3. Run cosine similarity search.
        Produces richer, more contextually aware results.
        """
        logger.info("[Strategy B] Query: %s", query)
        expanded_query = self._expander.expand(query)
        vector = self._embedder.embed(expanded_query)
        results = self._store.similarity_search(vector)
        return RetrievalResult(
            strategy="B",
            original_query=query,
            searched_query=expanded_query,
            results=results,
        )
