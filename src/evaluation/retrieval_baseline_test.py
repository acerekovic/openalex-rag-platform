"""Tests for dense, sparse, and hybrid baseline evaluation."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from qdrant_client import QdrantClient

from src.api.schemas import RetrievalMetadata
from src.evaluation.metrics import EvaluationExample
from src.evaluation.retrieval_baseline import (
    build_evaluation_report,
    run_evaluation,
)
from src.retrieval.dense import DenseEncoder


class FixedEncoder(DenseEncoder):
    def __init__(self, model_name: str = "test-encoder") -> None:
        self.model_name = model_name

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class TestRunEvaluation(unittest.TestCase):
    def test_runs_all_modes_and_returns_comparable_reports(self) -> None:
        examples = [EvaluationExample("Where is the command?", ["relevant"])]
        dense = MagicMock()
        dense.search.return_value = [
            ("relevant", 0.9, {}),
            ("other", 0.8, {}),
        ]
        sparse = MagicMock()
        sparse.search.return_value = [
            ("other", 3.0, {}),
            ("relevant", 2.0, {}),
        ]
        hybrid = MagicMock()
        hybrid.retrieve.return_value = (
            [SimpleNamespace(chunk_id="relevant")],
            None,
            RetrievalMetadata(
                requested_mode="hybrid",
                policy="strict",
                executed_mode="hybrid",
            ),
        )

        report = run_evaluation(examples, dense, sparse, hybrid, [1, 2])

        self.assertEqual(report["dense"]["metrics"]["recall@1"], 1.0)
        self.assertEqual(report["sparse"]["metrics"]["recall@1"], 0.0)
        self.assertEqual(report["sparse"]["metrics"]["mrr@2"], 0.5)
        self.assertEqual(report["hybrid"]["metrics"]["recall@1"], 1.0)
        dense.search.assert_called_once_with("Where is the command?", top_k=2)
        sparse.search.assert_called_once_with("Where is the command?", top_k=2)
        hybrid.retrieve.assert_called_once_with(
            "Where is the command?",
            top_k=2,
            policy="strict",
        )

    def test_build_evaluation_report_uses_isolated_real_storage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            corpus = root / "corpus"
            corpus.mkdir()
            doc_path = corpus / "replica_runbook.md"
            doc_path.write_text(
                "# Replica Runbook\n\n"
                "## Health\n\n"
                "Check Patroni topology before taking action.\n\n"
                "## Promotion\n\n"
                "Promote the elected standby with pg_ctl promote.\n",
                encoding="utf-8",
            )
            bm25_path = root / "index" / "bm25.pkl"
            examples = [
                EvaluationExample(
                    "How do I promote the standby?",
                    ["replica_runbook#c001"],
                )
            ]
            client = QdrantClient(":memory:")
            try:
                report = build_evaluation_report(
                    examples=examples,
                    corpus_dir=corpus,
                    qdrant_client=client,
                    encoder=FixedEncoder(),
                    bm25_index_path=bm25_path,
                    collection_name="test_evaluation",
                    rrf_k=10,
                    dense_weight=1.0,
                    sparse_weight=1.0,
                    ks=[1, 2],
                )
            finally:
                client.close()

            self.assertTrue(bm25_path.exists())
            self.assertEqual(report["corpus_file_count"], 1)
            self.assertEqual(report["indexed_chunk_count"], 2)
            self.assertEqual(
                set(report["modes"]), {"dense", "sparse", "hybrid"}
            )
            self.assertIn("recall@2", report["modes"]["hybrid"]["metrics"])
            self.assertIn("ndcg@2", report["modes"]["hybrid"]["metrics"])

if __name__ == "__main__":
    unittest.main()
