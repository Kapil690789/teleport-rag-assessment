"""
src/query_expander.py
Uses Gemini GenerativeModel to rewrite/expand a user query
into a more embedding-friendly format (Strategy B).

Mocks vertexai.language_models.GenerativeModel behaviour.
"""
from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import google.generativeai as genai

from .config import settings

logger = logging.getLogger(__name__)


EXPANSION_PROMPT = """\
You are a search query optimisation expert.
Your task is to rewrite the user's query to maximise semantic similarity \
with relevant technical documentation.

Rules:
- Expand abbreviations and acronyms
- Add related technical synonyms and concepts
- Keep the core intent intact
- Output ONLY the rewritten query — no explanation, no preamble

Original query: {query}
Rewritten query:"""


# Interface for query expansion

@runtime_checkable
class QueryExpanderProtocol(Protocol):
    def expand(self, query: str) -> str: ...


# Mock implementation for local testing

class MockQueryExpander:
    """
    Simulates query expansion using a simple rule-based system.
    Satisfies the 'Mocking' requirement for the GenerativeModel.
    """

    MAPPINGS = {
        "peak load": "horizontal scaling, auto-scaling, high throughput, demand surges",
        "security": "OAuth 2.0, PKCE, JWT, mutual TLS, authentication, encryption",
        "eta": "estimated time of arrival, predictive model, routing latency, Dijkstra",
        "disaster": "recovery time objective, failover, high availability, WAL streaming",
        "real time": "Kafka, event-driven, message broker, asynchronous updates",
    }

    def expand(self, query: str) -> str:
        """Add contextually relevant keywords based on detected topics."""
        query_lower = query.lower()
        additions = []
        for key, context in self.MAPPINGS.items():
            if key in query_lower:
                additions.append(context)

        if not additions:
            return f"{query} (expanded context: technical architecture, logistics)"

        return f"{query} (related: {', '.join(additions)})"


# Gemini API implementation

class GeminiQueryExpander:
    """
    Rewrites a user query using Gemini to improve retrieval quality.
    Simulates vertexai.language_models.GenerativeModel.predict()
    """

    def __init__(self) -> None:
        if settings.use_mock or not settings.gemini_api_key:
            self._mock = MockQueryExpander()
            logger.warning("GeminiQueryExpander running in MOCK mode (rule-based)")
        else:
            self._mock = None
            genai.configure(api_key=settings.gemini_api_key)
            self._model = genai.GenerativeModel(settings.generative_model)
            logger.info(
                "GeminiQueryExpander initialised with model: %s",
                settings.generative_model,
            )

    def expand(self, query: str) -> str:
        """Returns an expanded version of the query or mock."""
        if self._mock:
            expanded = self._mock.expand(query)
            logger.info("Query expanded (MOCK):\n  Original : %s\n  Expanded : %s", query, expanded)
            return expanded

        prompt = EXPANSION_PROMPT.format(query=query)
        try:
            response = self._model.generate_content(prompt)
            expanded = response.text.strip()
            logger.info("Query expanded:\n  Original : %s\n  Expanded : %s", query, expanded)
            return expanded
        except Exception as exc:
            logger.warning(
                "Query expansion failed (%s) — falling back to original query", exc
            )
            return query
