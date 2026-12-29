"""Compare hybrid and one-hop retrieval over an evaluation dataset."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from src.core.config import get_settings
from src.evaluation.metrics import EvaluationExample, evaluate_rankings
from src.retrieval.dense import DenseRetriever
from src.retrieval.graph import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import SparseRetriever


def load_dataset(
    path: Path,
) -> list[EvaluationExample]:
    """Loads and validates query records for the comparison evaluation.

    Args:
        path: JSON dataset containing queries and relevant work IDs.

    Returns:
        Validated evaluation examples.

    Raises:
        ValueError: If the dataset is empty or contains invalid records.
    """
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    examples = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Each evaluation row must be an object.")
        query = row.get("query")
        relevant = row.get("relevant_work_ids")
        if (
            not isinstance(query, str)
            or not query.strip()
            or not isinstance(relevant, list)
            or not relevant
            or any(
                not isinstance(work_id, str) or not work_id
                for work_id in relevant
            )
        ):
            raise ValueError(
                "Each row needs a query and non-empty relevant_work_ids list."
            )
        canonical_relevant = [
            _canonical_work_id(work_id) for work_id in relevant
        ]
        if any(
            not re.fullmatch(r"W\d+", work_id) for work_id in canonical_relevant
        ):
            raise ValueError(
                "relevant_work_ids must be valid OpenAlex Work IDs."
            )
        if len(set(canonical_relevant)) != len(canonical_relevant):
            raise ValueError(
                "relevant_work_ids must not contain duplicate work IDs."
            )
        examples.append(
            EvaluationExample(
                query=query, relevant_chunk_ids=canonical_relevant
            )
        )
    return examples


def _canonical_work_id(value: str) -> str:
    """Extracts a canonical OpenAlex work ID from an ID or URL.

    Args:
        value: OpenAlex work ID or URL.

    Returns:
        The final path component without a trailing slash.
    """
    return value.rstrip("/").rsplit("/", 1)[-1]


def evaluate(
    dataset_path: Path,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluates hybrid and one-hop retrieval against a labeled dataset.

    Args:
        dataset_path: JSON dataset containing queries and relevant work IDs.
        top_k: Maximum retrieval depth and metric cutoff to report.

    Returns:
        A report containing aggregate metrics and per-query results.

    Raises:
        ValueError: If the dataset or requested evaluation options are invalid.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    examples = load_dataset(dataset_path)
    settings = get_settings()
    dense = DenseRetriever(collection_name=settings.qdrant_collection_name)
    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=SparseRetriever(index_path=settings.bm25_index_path),
        k=settings.rrf_k,
        dense_weight=settings.dense_weight,
        sparse_weight=settings.sparse_weight,
    )
    graph = Neo4jGraphStore.connect(
        uri=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
    )
    def retrieve_hybrid(query: str) -> list[tuple[str, float, dict[str, Any]]]:
        """Retrieves strict-policy hybrid results for one evaluation query.

        Args:
            query: Evaluation query text.

        Returns:
            Chunk IDs, scores, and payloads in retrieval order.
        """
        chunks, _, _ = hybrid.retrieve(query, top_k=top_k, policy="strict")
        return [
            (chunk.chunk_id, chunk.score, chunk.model_dump())
            for chunk in chunks
        ]

    systems: dict[str, Any] = {
        "hybrid": retrieve_hybrid,
        "one_hop": lambda query: graph.retrieve(query, top_k=top_k),
    }
    metric_cutoffs = [k for k in (1, 3, 5, 10) if k <= top_k]
    results: dict[str, Any] = {}
    try:
        for system_name, retrieve in systems.items():
            rankings: list[list[str]] = []
            latencies_ms: list[float] = []
            for example in examples:
                started = time.perf_counter()
                raw_results = retrieve(example.query)
                latencies_ms.append((time.perf_counter() - started) * 1000)
                ranking = list(
                    dict.fromkeys(
                        _canonical_work_id(
                            str(payload.get("doc_id") or chunk_id)
                        )
                        for chunk_id, _, payload in raw_results
                    )
                )
                rankings.append(ranking)

            measured = evaluate_rankings(examples, rankings, ks=metric_cutoffs)
            for query_result, latency_ms in zip(
                measured["queries"], latencies_ms
            ):
                query_result["latency_ms"] = round(latency_ms, 3)
            measured["latency_ms"] = {
                "mean": round(statistics.fmean(latencies_ms), 3),
                "p95": round(
                    sorted(latencies_ms)[
                        min(
                            len(latencies_ms) - 1,
                            int(0.95 * len(latencies_ms)),
                        )
                    ],
                    3,
                ),
            }
            results[system_name] = measured
    finally:
        graph.close()
    return {
        "dataset": str(dataset_path),
        "top_k": top_k,
        "systems": results,
    }


def main() -> None:
    """Runs the configured retrieval comparison and writes its JSON report."""
    parser = argparse.ArgumentParser(
        description="Compare retrieval systems over OpenAlex."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, default=Path("results/latest_results.json")
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    result = evaluate(args.dataset, top_k=args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
