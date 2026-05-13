"""
src/config.py
Centralised settings loaded from .env
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    generative_model: str
    embedding_model: str
    mongodb_uri: str
    mongodb_db: str
    mongodb_collection: str
    atlas_vector_index: str
    top_k: int
    embedding_dim: int
    use_mock: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        # MONGODB_URI is still required for the vector store to work
        mongodb_uri = os.getenv("MONGODB_URI")
        if not mongodb_uri:
            raise EnvironmentError("Missing required env var: MONGODB_URI")

        api_key = os.getenv("GEMINI_API_KEY")
        # Explicit mock flag or missing/placeholder key
        use_mock = (
            os.getenv("USE_MOCK", "false").lower() == "true" 
            or not api_key 
            or "YOUR_API_KEY" in api_key
        )

        return cls(
            gemini_api_key=api_key if api_key and "YOUR_API_KEY" not in api_key else None,
            generative_model=os.getenv("GEMINI_GENERATIVE_MODEL", "gemini-2.5-flash"),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"),
            mongodb_uri=mongodb_uri,
            mongodb_db=os.getenv("MONGODB_DB", "teleport_rag"),
            mongodb_collection=os.getenv("MONGODB_COLLECTION", "documents"),
            atlas_vector_index=os.getenv("ATLAS_VECTOR_INDEX", "vector_index"),
            top_k=int(os.getenv("TOP_K", "3")),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "3072")),
            use_mock=use_mock,
        )


# Singleton — import this everywhere
settings = Settings.from_env()
