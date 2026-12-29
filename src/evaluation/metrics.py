"""Dataset validation and ranking metrics for retrieval evaluations."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvaluationExample:
    """Evaluation query and the chunk IDs judged relevant to it."""

    query: str
    relevant_chunk_ids: list[str]


def load_eval_dataset(path: Path) -> list[EvaluationExample]:
    """Load and validate query and relevant-chunk records from JSON.

    Args:
        path: Path to the evaluation dataset.

    Returns:
        Validated evaluation examples.

    Raises:
        ValueError: If the dataset is empty or contains invalid records.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    examples: list[EvaluationExample] = []
    for index, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Dataset entry {index} must be a JSON object.")

        query = row.get("query")
        relevant_chunk_ids = row.get("relevant_chunk_ids")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                f"Dataset entry {index} must have a non-empty query."
            )
        if (
            not isinstance(relevant_chunk_ids, list)
            or not relevant_chunk_ids
            or any(
                not isinstance(chunk_id, str) or not chunk_id
                for chunk_id in relevant_chunk_ids
            )
        ):
            raise ValueError(
                f"Dataset entry {index} must have non-empty relevant_chunk_ids."
            )
        if len(set(relevant_chunk_ids)) != len(relevant_chunk_ids):
            raise ValueError(
                f"Dataset entry {index} contains duplicate relevant chunk IDs."
            )

        examples.append(
            EvaluationExample(
                query=query,
                relevant_chunk_ids=relevant_chunk_ids,
            )
        )

    return examples


def recall_at_k(
    relevant_chunk_ids: list[str], ranked_chunk_ids: list[str], k: int
) -> float:
    """Calculates the fraction of relevant chunks in the first ``k`` results.

    Args:
        relevant_chunk_ids: IDs considered relevant to the query.
        ranked_chunk_ids: Result IDs in retrieval order.
        k: Number of top-ranked results to evaluate.

    Returns:
        Fraction of relevant IDs present in the first ``k`` results.

    Raises:
        ValueError: If ``k`` is not positive or no relevant IDs are supplied.
    """
    if k < 1:
        raise ValueError("k must be a positive integer.")
    if not relevant_chunk_ids:
        raise ValueError("At least one relevant chunk ID is required.")

    relevant = set(relevant_chunk_ids)
    found = relevant.intersection(ranked_chunk_ids[:k])
    return len(found) / len(relevant)


def reciprocal_rank_at_k(
    relevant_chunk_ids: list[str],
    ranked_chunk_ids: list[str],
    k: int,
) -> float:
    """Calculate the reciprocal rank of the first relevant result within ``k``.

    Args:
        relevant_chunk_ids: IDs considered relevant to the query.
        ranked_chunk_ids: Result IDs in retrieval order.
        k: Number of top-ranked results to evaluate.

    Returns:
        Reciprocal rank of the first relevant result, or ``0.0`` if none
        is found.

    Raises:
        ValueError: If ``k`` is not positive or no relevant IDs are supplied.
    """
    if k < 1:
        raise ValueError("k must be a positive integer.")
    if not relevant_chunk_ids:
        raise ValueError("At least one relevant chunk ID is required.")

    relevant = set(relevant_chunk_ids)
    for rank, chunk_id in enumerate(ranked_chunk_ids[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    relevant_chunk_ids: list[str], ranked_chunk_ids: list[str], k: int
) -> float:
    """Calculate normalized discounted cumulative gain for binary relevance.

    Args:
        relevant_chunk_ids: IDs considered relevant to the query.
        ranked_chunk_ids: Result IDs in retrieval order.
        k: Number of top-ranked results to evaluate.

    Returns:
        nDCG score between 0.0 and 1.0.

    Raises:
        ValueError: If ``k`` is not positive or no relevant IDs are supplied.
    """
    if k < 1:
        raise ValueError("k must be a positive integer.")
    if not relevant_chunk_ids:
        raise ValueError("At least one relevant chunk ID is required.")

    relevant = set(relevant_chunk_ids)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked_chunk_ids[:k], start=1)
        if chunk_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def evaluate_rankings(
    examples: list[EvaluationExample],
    rankings: list[list[str]],
    ks: list[int],
) -> dict[str, Any]:
    """Calculate macro-averaged retrieval metrics for query rankings.

    Args:
        examples: Evaluation queries and their relevant chunk IDs.
        rankings: Retrieved chunk IDs for each query, in ranking order.
        ks: Unique positive cutoffs at which to calculate metrics.

    Returns:
        Aggregate metrics and per-query rankings and scores.

    Raises:
        ValueError: If inputs are empty, mismatched, or contain invalid cutoffs.
    """
    if not examples:
        raise ValueError("At least one evaluation example is required.")
    if len(examples) != len(rankings):
        raise ValueError(
            "There must be exactly one ranking for each evaluation example."
        )
    if not ks or any(k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("ks must contain unique positive integers.")

    query_results: list[dict[str, Any]] = []
    totals = {f"recall@{k}": 0.0 for k in ks}
    totals.update({f"mrr@{k}": 0.0 for k in ks})
    totals.update({f"ndcg@{k}": 0.0 for k in ks})

    for example, ranked_ids in zip(examples, rankings):
        query_metrics: dict[str, float] = {}
        for k in ks:
            query_metrics[f"recall@{k}"] = recall_at_k(
                example.relevant_chunk_ids,
                ranked_ids,
                k,
            )
            query_metrics[f"mrr@{k}"] = reciprocal_rank_at_k(
                example.relevant_chunk_ids,
                ranked_ids,
                k,
            )
            query_metrics[f"ndcg@{k}"] = ndcg_at_k(
                example.relevant_chunk_ids,
                ranked_ids,
                k,
            )
        for metric, value in query_metrics.items():
            totals[metric] += value

        query_results.append(
            {
                "query": example.query,
                "relevant_chunk_ids": example.relevant_chunk_ids,
                "ranked_chunk_ids": ranked_ids,
                "metrics": query_metrics,
            }
        )

    count = len(examples)
    return {
        "query_count": count,
        "metrics": {metric: value / count for metric, value in totals.items()},
        "queries": query_results,
    }
