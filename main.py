"""
main.py  —  Entry point
Usage:
    python main.py --ingest        # Step 1: embed & store documents
    python main.py --benchmark     # Step 2: run A vs B comparison
    python main.py --all           # Both steps at once (recommended first run)
"""
from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teleport RAG Pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ingest", action="store_true", help="Ingest documents into MongoDB")
    group.add_argument("--benchmark", action="store_true", help="Run Strategy A vs B benchmark")
    group.add_argument("--all", action="store_true", help="Ingest then benchmark")
    return parser.parse_args()


def run_ingest() -> None:
    from src.pipeline import RAGPipeline
    pipeline = RAGPipeline()
    count = pipeline.ingest()
    print(f"\nIngestion complete. {count} documents stored in MongoDB Atlas.\n")
    print("IMPORTANT: Make sure you have created the Atlas Vector Search index!")
    print("See README.md -> 'MongoDB Atlas Setup' for instructions.\n")


def run_benchmark() -> None:
    from src.benchmarker import Benchmarker
    benchmarker = Benchmarker()
    benchmarker.run()


def main() -> None:
    args = parse_args()
    try:
        if args.ingest or args.all:
            run_ingest()
        if args.benchmark or args.all:
            run_benchmark()
    except EnvironmentError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
