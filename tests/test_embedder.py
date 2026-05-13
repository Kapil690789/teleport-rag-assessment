"""
tests/test_embedder.py
Pytest suite — mocks Gemini API, tests embedding logic.
"""
import pytest
from unittest.mock import MagicMock, patch

from src.embedder import GeminiEmbedder


FAKE_VECTOR = [0.1] * 768


@pytest.fixture()
def mock_genai(monkeypatch):
    """Patch genai.embed_content and settings to test the real integration path."""
    # Force use_mock to False and provide a fake key so real logic is executed
    monkeypatch.setattr("src.embedder.settings", MagicMock(
        use_mock=False,
        gemini_api_key="fake_key",
        embedding_model="text-embedding-004",
        embedding_dim=768
    ))
    
    mock = MagicMock(return_value={"embedding": FAKE_VECTOR})
    monkeypatch.setattr("src.embedder.genai.embed_content", mock)
    monkeypatch.setattr("src.embedder.genai.configure", MagicMock())
    return mock


def test_embed_returns_vector(mock_genai):
    embedder = GeminiEmbedder()
    result = embedder.embed("test query")
    assert isinstance(result, list)
    assert len(result) == 768
    assert result[0] == 0.1


def test_embed_batch_calls_api_per_document(mock_genai):
    embedder = GeminiEmbedder()
    texts = ["doc one", "doc two", "doc three"]
    results = embedder.embed_batch(texts)
    assert len(results) == 3
    assert mock_genai.call_count == 3


def test_embed_retries_on_failure(monkeypatch):
    """Should retry up to 3 times then raise."""
    monkeypatch.setattr("src.embedder.settings", MagicMock(
        use_mock=False,
        gemini_api_key="fake_key",
        embedding_model="text-embedding-004"
    ))
    monkeypatch.setattr("src.embedder.genai.configure", MagicMock())
    monkeypatch.setattr("src.embedder.time.sleep", MagicMock())

    call_count = 0
    def flaky(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        raise ConnectionError("API unavailable")

    monkeypatch.setattr("src.embedder.genai.embed_content", flaky)
    embedder = GeminiEmbedder()

    with pytest.raises(RuntimeError, match="Embedding failed"):
        embedder.embed("failing query")

    assert call_count == 3  # exactly 3 retry attempts
