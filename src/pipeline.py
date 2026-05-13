"""
src/pipeline.py
Orchestrates the full RAG pipeline:
  1. Load documents
  2. Generate embeddings
  3. Upsert into MongoDB Atlas
"""
from __future__ import annotations

import logging

from .embedder import GeminiEmbedder
from .vector_store import MongoVectorStore
from data.documents import DOCUMENTS

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end ingestion pipeline.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest()           # one-time setup
    """

    def __init__(
        self,
        embedder: GeminiEmbedder | None = None,
        store: MongoVectorStore | None = None,
    ) -> None:
        self._embedder = embedder or GeminiEmbedder()
        self._store = store or MongoVectorStore()

    def ingest(self, documents: list[str] | None = None) -> int:
        """
        Embed and store all documents.
        Returns count of documents ingested.
        """
        docs = documents or DOCUMENTS
        logger.info("Starting ingestion of %d documents ...", len(docs))

        print(f"Generating embeddings for {len(docs)} documents...")
        embeddings = self._embedder.embed_batch(docs)

        print("Upserting into MongoDB Atlas...")
        count = self._store.upsert_documents(
            chunks=docs,
            embeddings=embeddings,
            metadata=[{"source": "teleport_docs", "index": i} for i in range(len(docs))],
        )
        print(f"Ingested {count} documents successfully.\n")
        return count

    def document_count(self) -> int:
        return self._store.count()
