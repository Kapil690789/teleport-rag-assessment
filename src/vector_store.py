"""
src/vector_store.py
MongoDB Atlas Vector Search store.
Handles ingestion and cosine-similarity retrieval.
"""
from __future__ import annotations

import logging
from typing import Any

from pymongo import MongoClient
from pymongo.collection import Collection

from .config import settings

logger = logging.getLogger(__name__)


class MongoVectorStore:
    """
    Stores document chunks + their embeddings in MongoDB Atlas.
    Uses Atlas Vector Search ($vectorSearch) for retrieval.

    Document schema:
    {
        "_id": ObjectId,
        "chunk_id": str,          # unique slug
        "text": str,              # raw chunk text
        "embedding": list[float], # Gemini embedding vector
        "metadata": dict          # optional extra info
    }
    """

    def __init__(self) -> None:
        self._client: MongoClient = MongoClient(settings.mongodb_uri)
        self._collection: Collection = (
            self._client[settings.mongodb_db][settings.mongodb_collection]
        )
        logger.info(
            "MongoVectorStore connected → db=%s  collection=%s",
            settings.mongodb_db,
            settings.mongodb_collection,
        )

    # Ingestion logic

    def upsert_documents(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: list[dict] | None = None,
    ) -> int:
        """
        Upsert documents with their embeddings.
        Returns number of documents inserted/updated.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        metadata = metadata or [{} for _ in chunks]
        ops = []
        for i, (text, vector, meta) in enumerate(zip(chunks, embeddings, metadata)):
            chunk_id = f"chunk_{i:04d}"
            doc = {
                "chunk_id": chunk_id,
                "text": text,
                "embedding": vector,
                "metadata": meta,
            }
            ops.append(doc)

        # Drop and re-insert for clean ingestion (idempotent pipeline run)
        self._collection.delete_many({})
        result = self._collection.insert_many(ops)
        logger.info("Upserted %d documents into MongoDB", len(result.inserted_ids))
        return len(result.inserted_ids)

    # Retrieval logic

    def similarity_search(
        self,
        query_vector: list[float],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Run Atlas Vector Search ($vectorSearch) using cosine similarity.
        Returns top_k results with score and text.

        NOTE: You must create the vector search index in Atlas UI first.
        Index name   : as set in ATLAS_VECTOR_INDEX env var
        Field        : embedding
        Dimensions   : match EMBEDDING_DIM in .env
        Similarity   : cosine
        """
        k = top_k or settings.top_k
        pipeline = [
            {
                "$vectorSearch": {
                    "index": settings.atlas_vector_index,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": k * 10,  # oversample for accuracy
                    "limit": k,
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "chunk_id": 1,
                    "text": 1,
                    "metadata": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        results = list(self._collection.aggregate(pipeline))
        logger.debug("Vector search returned %d results", len(results))
        return results

    # Utilities

    def count(self) -> int:
        return self._collection.count_documents({})

    def clear(self) -> None:
        self._collection.delete_many({})
        logger.info("Collection cleared")

    def close(self) -> None:
        self._client.close()
