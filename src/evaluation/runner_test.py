"""Tests for the OpenAlex retrieval comparison runner."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.runner import evaluate, load_dataset


def test_load_dataset_normalizes_openalex_urls(tmp_path: Path) -> None:
    dataset = tmp_path / "eval.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "query": "graph retrieval",
                    "relevant_work_ids": ["https://openalex.org/W123"],
                }
            ]
        ),
        encoding="utf-8",
    )

    examples = load_dataset(dataset)

    assert examples[0].relevant_chunk_ids == ["W123"]


def test_load_dataset_rejects_duplicate_ids_after_normalization(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "eval.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "query": "graph retrieval",
                    "relevant_work_ids": ["W123", "https://openalex.org/W123"],
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate work IDs"):
        load_dataset(dataset)


def test_evaluate_records_latency_for_each_query_and_system(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        '[{"query":"Find the work","relevant_work_ids":["W1"]}]',
        encoding="utf-8",
    )
    settings = SimpleNamespace(
        qdrant_collection_name="test",
        bm25_index_path=tmp_path / "bm25.pkl",
        rrf_k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
        neo4j_uri="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="secret",
    )
    hybrid_chunk = SimpleNamespace(
        chunk_id="W1#c000",
        score=1.0,
        model_dump=lambda: {
            "doc_id": "W1",
            "content": "Relevant work",
            "metadata": {},
        },
    )
    hybrid_retriever = MagicMock()
    hybrid_retriever.retrieve.return_value = ([hybrid_chunk], None, None)
    graph_store = MagicMock()
    graph_store.retrieve.return_value = [
        ("W1", 1.0, {"title": "Relevant work"})
    ]
    timer_values = iter([1.0, 1.125, 2.0, 2.5, 3.0, 3.125, 4.0, 4.5])

    with (
        patch("src.evaluation.runner.get_settings", return_value=settings),
        patch("src.evaluation.runner.DenseRetriever"),
        patch("src.evaluation.runner.SparseRetriever"),
        patch(
            "src.evaluation.runner.HybridRetriever",
            return_value=hybrid_retriever,
        ),
        patch(
            "src.evaluation.runner.Neo4jGraphStore.connect",
            return_value=graph_store,
        ),
        patch(
            "src.evaluation.runner.time.perf_counter",
            side_effect=lambda: next(timer_values),
        ),
    ):
        report = evaluate(dataset_path)
        top_ten_report = evaluate(dataset_path, top_k=10)

    assert report["systems"]["hybrid"]["queries"][0]["latency_ms"] == 125.0
    assert report["systems"]["one_hop"]["queries"][0]["latency_ms"] == 500.0
    assert report["systems"]["hybrid"]["latency_ms"]["mean"] == 125.0
    assert report["systems"]["one_hop"]["latency_ms"]["mean"] == 500.0
    assert "recall@5" in report["systems"]["hybrid"]["metrics"]
    assert "recall@10" not in report["systems"]["hybrid"]["metrics"]
    assert "recall@10" in top_ten_report["systems"]["hybrid"]["metrics"]
    assert graph_store.close.call_count == 2


def test_evaluate_rejects_non_positive_top_k() -> None:
    with pytest.raises(ValueError, match="top_k must be positive"):
        evaluate(Path("unused.json"), top_k=0)
