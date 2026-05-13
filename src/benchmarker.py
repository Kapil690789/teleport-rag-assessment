"""
src/benchmarker.py
Runs Strategy A vs Strategy B for benchmark queries,
prints a table, and writes retrieval_benchmark.md.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from tabulate import tabulate

from .retriever import RAGRetriever, RetrievalResult

logger = logging.getLogger(__name__)

BENCHMARK_QUERIES: list[str] = [
    "How does the system handle peak load?",
    "What security mechanisms protect the API authentication layer?",
    "How is estimated time of arrival calculated for shipments?",
    "What happens to the system during a disaster or outage?",
    "How are carrier partner updates processed in real time?",
]


class Benchmarker:
    """
    Runs all benchmark queries through both strategies and produces:
      - Console table output
      - retrieval_benchmark.md
      - benchmark_results.json
    """

    def __init__(self, retriever: RAGRetriever | None = None) -> None:
        self._retriever = retriever or RAGRetriever()
        self._output_dir = Path(".")

    def run(self) -> None:
        print("\n" + "=" * 70)
        print("  RAG BENCHMARK: Strategy A (Raw) vs Strategy B (AI-Enhanced)")
        print("=" * 70 + "\n")

        all_results: list[dict] = []

        for query in BENCHMARK_QUERIES:
            print(f"Query: {query}\n")

            result_a = self._retriever.strategy_a(query)
            result_b = self._retriever.strategy_b(query)

            self._print_comparison(result_a, result_b)
            all_results.append({
                "query": query,
                "strategy_a": result_a.to_dict(),
                "strategy_b": result_b.to_dict(),
            })
            print()

        self._write_json(all_results)
        self._write_markdown(all_results)
        print("Reports written: retrieval_benchmark.md | benchmark_results.json")

    # ── Private helpers ──────────────────────────────────────────────────────

    def _print_comparison(
        self,
        result_a: RetrievalResult,
        result_b: RetrievalResult,
    ) -> None:
        rows = []
        for i in range(max(len(result_a.results), len(result_b.results))):
            a = result_a.results[i] if i < len(result_a.results) else {}
            b = result_b.results[i] if i < len(result_b.results) else {}
            rows.append([
                i + 1,
                f"{a.get('score', 0):.4f}",
                a.get("text", "")[:55] + "...",
                f"{b.get('score', 0):.4f}",
                b.get("text", "")[:55] + "...",
            ])

        print(tabulate(
            rows,
            headers=["#", "Score A", "Top Result A", "Score B", "Top Result B"],
            tablefmt="rounded_outline",
        ))

        if result_b.searched_query != result_b.original_query:
            print(f"\nExpanded query (B): {result_b.searched_query[:100]}")

    def _write_json(self, results: list[dict]) -> None:
        path = self._output_dir / "benchmark_results.json"
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def _write_markdown(self, results: list[dict]) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        from .config import settings
        lines = [
            "# Retrieval Benchmark: Strategy A vs Strategy B",
            "",
            f"> Generated: {ts}",
            "",
            "## Methodology",
            "",
            "| Component | Strategy A (Raw Vector Search) | Strategy B (AI-Enhanced) |",
            "|---|---|---|",
            "| Query pre-processing | None | Gemini rewrites & expands query |",
            f"| Embedding model | {settings.embedding_model} | {settings.embedding_model} |",
            "| Vector store | MongoDB Atlas Vector Search | MongoDB Atlas Vector Search |",
            "| Similarity metric | **Cosine** | **Cosine** |",
            "| Extra LLM call | ❌ | ✅ (query expansion) |",
            "",
            "### Why Cosine over Euclidean?",
            "",
            "Cosine similarity measures the **angle** between vectors, making it "
            "invariant to magnitude. This is ideal for text embeddings where the "
            "direction of the vector encodes semantic meaning, not its length. "
            "Euclidean distance would penalise longer documents that produce "
            "larger-magnitude embeddings, introducing length bias unrelated to topic "
            "similarity.",
            "",
            "---",
            "",
            "## Results",
            "",
        ]

        for item in results:
            q = item["query"]
            a = item["strategy_a"]
            b = item["strategy_b"]

            lines += [
                f"### Query: _{q}_",
                "",
                f"**Strategy B expanded query:** _{b['searched_query']}_",
                "",
                "| Rank | Score A | Chunk A (preview) | Score B | Chunk B (preview) |",
                "|---|---|---|---|---|",
            ]
            for i in range(max(len(a["results"]), len(b["results"]))):
                ra = a["results"][i] if i < len(a["results"]) else {}
                rb = b["results"][i] if i < len(b["results"]) else {}
                lines.append(
                    f"| {i+1} "
                    f"| {ra.get('score', 0):.4f} "
                    f"| {ra.get('text_preview', '')[:60]}... "
                    f"| {rb.get('score', 0):.4f} "
                    f"| {rb.get('text_preview', '')[:60]}... |"
                )
            lines.append("")

        lines += [
            "---",
            "",
            "## Production Migration: Vertex AI Vector Search (Matching Engine)",
            "",
            "| Step | Action |",
            "|---|---|",
            "| 1 | Replace `GeminiEmbedder` → `vertexai.language_models.TextEmbeddingModel` |",
            "| 2 | Replace `MongoVectorStore` → `google.cloud.aiplatform.MatchingEngineIndex` |",
            "| 3 | Replace `GeminiQueryExpander` → `vertexai.generative_models.GenerativeModel` |",
            "| 4 | Deploy index to `MatchingEngineIndexEndpoint` with VPC peering |",
            "| 5 | Set `approximateNeighborsCount` for ANN tuning on large corpora |",
            "| 6 | Enable IAM-based access control per GCP project |",
            "",
            "The local protocol-based abstractions (`EmbedderProtocol`, `QueryExpanderProtocol`) "
            "mean swapping implementations requires changing only the constructor call — "
            "zero changes to retrieval or benchmarking logic.",
        ]

        path = self._output_dir / "retrieval_benchmark.md"
        path.write_text("\n".join(lines), encoding="utf-8")
