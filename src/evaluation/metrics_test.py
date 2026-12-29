"""Tests for retrieval metric calculations."""

import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.metrics import (
    EvaluationExample,
    evaluate_rankings,
    load_eval_dataset,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_recall_at_k_counts_relevant_chunks_in_top_k(self) -> None:
        self.assertEqual(
            recall_at_k(["a", "b"], ["x", "b", "a"], 2),
            0.5,
        )

    def test_reciprocal_rank_at_k_uses_first_relevant_rank(self) -> None:
        self.assertEqual(
            reciprocal_rank_at_k(["a", "b"], ["x", "b", "a"], 3),
            0.5,
        )

    def test_metrics_are_zero_when_no_relevant_chunk_is_retrieved(self) -> None:
        self.assertEqual(recall_at_k(["a"], ["b", "c"], 2), 0.0)
        self.assertEqual(reciprocal_rank_at_k(["a"], ["b", "c"], 2), 0.0)
        self.assertEqual(ndcg_at_k(["a"], ["b", "c"], 2), 0.0)

    def test_ndcg_at_k_rewards_relevant_chunks_near_the_top(self) -> None:
        self.assertEqual(ndcg_at_k(["a", "b"], ["a", "b"], 2), 1.0)
        self.assertLess(ndcg_at_k(["a", "b"], ["x", "a"], 2), 1.0)

    def test_metrics_reject_invalid_cutoffs_and_empty_relevance(self) -> None:
        with self.assertRaises(ValueError):
            recall_at_k(["a"], ["a"], 0)
        with self.assertRaises(ValueError):
            reciprocal_rank_at_k([], ["a"], 1)

    def test_evaluate_rankings_returns_macro_averages_and_per_query_metrics(
        self,
    ) -> None:
        examples = [
            EvaluationExample("first", ["a"]),
            EvaluationExample("second", ["b", "c"]),
        ]

        report = evaluate_rankings(
            examples,
            [["a", "x"], ["x", "b"]],
            [1, 2],
        )

        self.assertEqual(report["query_count"], 2)
        self.assertEqual(report["metrics"]["recall@1"], 0.5)
        self.assertEqual(report["metrics"]["recall@2"], 0.75)
        self.assertEqual(report["metrics"]["mrr@1"], 0.5)
        self.assertEqual(report["metrics"]["mrr@2"], 0.75)
        self.assertEqual(report["queries"][1]["ranked_chunk_ids"], ["x", "b"])

    def test_load_eval_dataset_validates_json_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "dataset.json"
            dataset_path.write_text(
                json.dumps(
                    [
                        {
                            "query": "Where is the command?",
                            "relevant_chunk_ids": ["runbook#c001"],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            examples = load_eval_dataset(dataset_path)

        self.assertEqual(
            examples,
            [EvaluationExample("Where is the command?", ["runbook#c001"])],
        )

    def test_load_eval_dataset_rejects_empty_relevant_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "dataset.json"
            dataset_path.write_text(
                json.dumps([{"query": "Question?", "relevant_chunk_ids": []}]),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "relevant_chunk_ids"):
                load_eval_dataset(dataset_path)


if __name__ == "__main__":
    unittest.main()
