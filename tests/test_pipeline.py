"""
tests/test_pipeline.py
Tests the ingestion pipeline with mocked embedder and store.
"""
import pytest
from unittest.mock import MagicMock

from src.pipeline import RAGPipeline

FAKE_VECTOR = [0.0] * 768


@pytest.fixture()
def mock_embedder():
    m = MagicMock()
    m.embed_batch.return_value = [FAKE_VECTOR] * 10
    return m


@pytest.fixture()
def mock_store():
    m = MagicMock()
    m.upsert_documents.return_value = 10
    m.count.return_value = 10
    return m


@pytest.fixture()
def pipeline(mock_embedder, mock_store):
    return RAGPipeline(embedder=mock_embedder, store=mock_store)


def test_ingest_calls_embed_batch(pipeline, mock_embedder):
    docs = ["doc one", "doc two"]
    pipeline.ingest(documents=docs)
    mock_embedder.embed_batch.assert_called_once_with(docs)


def test_ingest_calls_upsert(pipeline, mock_store):
    docs = ["doc one", "doc two"]
    pipeline.ingest(documents=docs)
    mock_store.upsert_documents.assert_called_once()


def test_ingest_returns_count(pipeline):
    count = pipeline.ingest()
    assert count == 10


def test_document_count(pipeline, mock_store):
    assert pipeline.document_count() == 10
    mock_store.count.assert_called_once()


def test_ingest_uses_default_documents_if_none(pipeline, mock_embedder):
    """If no docs passed, should use the built-in DOCUMENTS list."""
    from data.documents import DOCUMENTS
    pipeline.ingest()
    args = mock_embedder.embed_batch.call_args[0][0]
    assert args == DOCUMENTS
