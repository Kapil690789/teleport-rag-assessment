"""
tests/test_retriever.py
Tests Strategy A and B with fully mocked dependencies.
No real API or DB calls are made.
"""
import pytest
from unittest.mock import MagicMock

from src.retriever import RAGRetriever, RetrievalResult

FAKE_VECTOR = [0.0] * 768
FAKE_RESULTS = [
    {"chunk_id": "chunk_0000", "text": "Auto-scaling handles peak load.", "score": 0.92},
    {"chunk_id": "chunk_0005", "text": "OAuth 2.0 secures authentication.", "score": 0.85},
    {"chunk_id": "chunk_0006", "text": "Prometheus monitors latency.", "score": 0.78},
]


@pytest.fixture()
def mock_embedder():
    m = MagicMock()
    m.embed.return_value = FAKE_VECTOR
    return m


@pytest.fixture()
def mock_store():
    m = MagicMock()
    m.similarity_search.return_value = FAKE_RESULTS
    return m


@pytest.fixture()
def mock_expander():
    m = MagicMock()
    m.expand.return_value = "expanded: horizontal scaling autoscaling load balancer"
    return m


@pytest.fixture()
def retriever(mock_embedder, mock_store, mock_expander):
    return RAGRetriever(
        embedder=mock_embedder,
        store=mock_store,
        expander=mock_expander,
    )


# ── Strategy A ───────────────────────────────────────────────────────────────

def test_strategy_a_returns_result(retriever, mock_embedder, mock_store):
    result = retriever.strategy_a("peak load query")

    assert isinstance(result, RetrievalResult)
    assert result.strategy == "A"
    assert result.original_query == "peak load query"
    assert result.searched_query == "peak load query"   # no expansion
    assert len(result.results) == 3

    mock_embedder.embed.assert_called_once_with("peak load query")
    mock_store.similarity_search.assert_called_once_with(FAKE_VECTOR)


def test_strategy_a_does_not_call_expander(retriever, mock_expander):
    retriever.strategy_a("anything")
    mock_expander.expand.assert_not_called()


# ── Strategy B ───────────────────────────────────────────────────────────────

def test_strategy_b_expands_query(retriever, mock_expander, mock_embedder):
    result = retriever.strategy_b("peak load query")

    assert result.strategy == "B"
    assert result.original_query == "peak load query"
    assert "expanded" in result.searched_query  # expanded query used

    mock_expander.expand.assert_called_once_with("peak load query")
    mock_embedder.embed.assert_called_once_with(result.searched_query)


def test_strategy_b_returns_results(retriever):
    result = retriever.strategy_b("any query")
    assert len(result.results) == 3


# ── to_dict ───────────────────────────────────────────────────────────────────

def test_result_to_dict_structure(retriever):
    result = retriever.strategy_a("test")
    d = result.to_dict()

    assert d["strategy"] == "A"
    assert "original_query" in d
    assert "searched_query" in d
    assert isinstance(d["results"], list)
    assert "rank" in d["results"][0]
    assert "score" in d["results"][0]
    assert "text_preview" in d["results"][0]
