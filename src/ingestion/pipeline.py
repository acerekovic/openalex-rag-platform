"""Load OpenAlex snapshots and coordinate indexing into retrieval stores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.core.config import get_settings
from src.indexing.vector import DualIndexer
from src.processing.documents import chunks_for_work, prepare_work
from src.retrieval.graph import Neo4jGraphStore


def load_jsonl_works(path: Path) -> list[dict[str, Any]]:
    """Load raw OpenAlex work records from a JSON Lines snapshot.

    Args:
        path: Path to the JSONL snapshot.

    Returns:
        Work records parsed from the snapshot.

    Raises:
        ValueError: If a non-empty line is invalid JSON or is not a JSON object.
    """
    works: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                work = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}."
                ) from exc
            if not isinstance(work, dict):
                raise ValueError(
                    f"Expected a JSON object on line {line_number} of {path}."
                )
            works.append(work)
    return works


def build_parser() -> argparse.ArgumentParser:
    """Creates the command-line parser for snapshot ingestion.

    Returns:
        Parser containing input, indexing, and batch-size options.
    """
    parser = argparse.ArgumentParser(
        description="Load and index an OpenAlex JSONL snapshot."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        required=True,
        help="Raw OpenAlex JSONL snapshot to ingest",
    )
    parser.add_argument("--max-works", type=int)
    parser.add_argument(
        "--skip-vector", action="store_true", help="Do not index into Qdrant"
    )
    parser.add_argument(
        "--skip-graph", action="store_true", help="Do not index into Neo4j"
    )
    return parser


def run_pipeline(args: argparse.Namespace) -> int:
    """Prepares a snapshot and indexes its works in configured backends.

    Args:
        args: Parsed ingestion command-line arguments.

    Returns:
        Process exit status, with zero indicating success.
    """
    settings = get_settings()
    raw_works = load_jsonl_works(args.input_jsonl)
    if args.max_works is not None and len(raw_works) > args.max_works:
        raw_works = raw_works[: args.max_works]

    prepared_works = [prepare_work(work) for work in raw_works]
    chunks = [
        chunk for work in prepared_works for chunk in chunks_for_work(work)
    ]
    print(
        f"Processed {len(prepared_works)} OpenAlex works into "
        f"{len(chunks)} chunks."
    )

    if not args.skip_vector:
        indexer = DualIndexer(
            bm25_index_path=settings.bm25_index_path,
            collection_name=settings.qdrant_collection_name,
        )
        result = indexer.run_chunks(
            chunks, indexed_documents=len(prepared_works)
        )
        print(
            f"Vector/BM25 indexing: {result.status}, "
            f"{result.total_chunks} chunks."
        )

    if not args.skip_graph:
        graph = Neo4jGraphStore.connect(
            uri=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=settings.neo4j_password,
        )
        try:
            indexed = graph.load_prepared_works(prepared_works)
            print(f"Neo4j graph indexing: {indexed} works.")
        finally:
            graph.close()
    return 0


def main() -> None:
    """Parses arguments and runs the ingestion pipeline."""
    parser = build_parser()
    args = parser.parse_args()
    if args.max_works is not None and args.max_works < 1:
        parser.error("--max-works must be positive")
    try:
        raise SystemExit(run_pipeline(args))
    except Exception as exc:
        parser.exit(1, f"OpenAlex pipeline failed: {exc}\n")


if __name__ == "__main__":
    main()
