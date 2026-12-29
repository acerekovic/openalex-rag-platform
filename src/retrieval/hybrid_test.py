"""Tests for hybrid retrieval and backend fallback behavior."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from src.retrieval.dense import (
    DenseCollectionMissing,
    DenseRetrievalUnavailable,
)
from src.retrieval.hybrid import (
    HybridRetriever,
    RetrievalUnavailableError,
    compute_rrf_scores,
)
from src.retrieval.sparse import (
    SparseIndexMissingError,
    SparseIndexUnavailableError,
)


class TestComputeRrfScores(unittest.TestCase):
    def test_scores_use_one_based_ranks_and_sum_across_lists(self) -> None:
        scores = compute_rrf_scores(
            [
                (["shared", "dense-only"], 2.0),
                (["shared", "sparse-only"], 1.0),
            ],
            k=10,
        )

        self.assertAlmostEqual(scores["shared"], 2.0 / 11 + 1.0 / 11)
        self.assertAlmostEqual(scores["dense-only"], 2.0 / 12)
        self.assertAlmostEqual(scores["sparse-only"], 1.0 / 12)

    def test_ranked_ids_can_tie_across_retrievers(self) -> None:
        scores = compute_rrf_scores(
            [
                (["first", "second"], 1.0),
                (["second", "first"], 1.0),
            ],
            k=60,
        )

        self.assertAlmostEqual(scores["first"], scores["second"])

    def test_empty_ranked_lists_produce_no_scores(self) -> None:
        self.assertEqual(compute_rrf_scores([([], 1.0), ([], 2.0)]), {})


class TestHybridRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.dense = MagicMock()
        self.sparse = MagicMock()
        self.retriever = HybridRetriever(
            dense_retriever=self.dense,
            sparse_retriever=self.sparse,
            k=10,
        )

    def test_explicit_configuration_does_not_load_settings(self) -> None:
        with patch(
            "src.retrieval.hybrid.get_settings",
            side_effect=AssertionError("settings should not be loaded"),
        ):
            retriever = HybridRetriever(
                dense_retriever=self.dense,
                sparse_retriever=self.sparse,
                k=20,
                dense_weight=0.5,
                sparse_weight=1.5,
            )

        self.assertEqual(retriever.k, 20)
        self.assertEqual(retriever.dense_weight, 0.5)
        self.assertEqual(retriever.sparse_weight, 1.5)

    def test_retrieve_fuses_rankings_and_assembles_payloads(self) -> None:
        dense_payload = {
            "doc_id": "doc-dense",
            "content": "Dense version",
            "section_path": ["Dense section"],
            "metadata": {"source": "dense"},
        }
        sparse_only_payload = {
            "doc_id": "doc-sparse",
            "content": "Sparse-only result",
            "section_path": ["Sparse section"],
        }
        self.dense.search.return_value = [
            ("shared", 0.912345, dense_payload),
            (
                "dense-only",
                0.8,
                {"doc_id": "doc-dense", "content": "Dense only"},
            ),
        ]
        self.sparse.search.return_value = [
            (
                "shared",
                4.25,
                {"doc_id": "other-doc", "content": "Sparse version"},
            ),
            ("sparse-only", 2.0, sparse_only_payload),
        ]

        results, debug_info, retrieval = self.retriever.retrieve(
            "replica promotion",
            top_k=3,
        )

        self.assertEqual(
            [result.chunk_id for result in results],
            ["shared", "dense-only", "sparse-only"],
        )
        self.assertEqual(results[0].doc_id, "doc-dense")
        self.assertEqual(results[0].content, "Dense version")
        self.assertEqual(results[0].section_path, ["Dense section"])
        self.assertEqual(results[0].dense_rank, 1)
        self.assertEqual(results[0].sparse_rank, 1)
        self.assertEqual(results[0].score, round(1 / 11 + 1 / 11, 6))
        self.assertEqual(results[1].dense_rank, 2)
        self.assertIsNone(results[1].sparse_rank)
        self.assertEqual(results[2].doc_id, "doc-sparse")
        self.assertIsNone(results[2].dense_rank)
        self.assertEqual(results[2].sparse_rank, 2)
        self.assertIsNone(debug_info)
        self.assertEqual(retrieval.requested_mode, "hybrid")
        self.assertEqual(retrieval.policy, "best_effort")
        self.assertEqual(retrieval.executed_mode, "hybrid")
        self.assertFalse(retrieval.degraded)
        self.assertEqual(retrieval.warnings, [])

        self.dense.search.assert_called_once_with("replica promotion", top_k=20)
        self.sparse.search.assert_called_once_with(
            "replica promotion", top_k=20
        )

    def test_weight_overrides_are_used_in_scores_and_debug_info(self) -> None:
        self.dense.search.return_value = [
            ("dense", 0.9, {"doc_id": "d", "content": "dense"})
        ]
        self.sparse.search.return_value = [
            ("sparse", 3.0, {"doc_id": "s", "content": "sparse"})
        ]

        results, debug_info, retrieval = self.retriever.retrieve(
            "query",
            top_k=2,
            debug=True,
            dense_weight_override=3.0,
            sparse_weight_override=0.5,
        )

        self.assertEqual(
            [result.chunk_id for result in results], ["dense", "sparse"]
        )
        self.assertEqual(results[0].score, round(3.0 / 11, 6))
        self.assertEqual(results[1].score, round(0.5 / 11, 6))
        self.assertEqual(
            debug_info,
            {
                "top_dense_ids": ["dense"],
                "top_sparse_ids": ["sparse"],
                "fused_ranking": [
                    {
                        "chunk_id": "dense",
                        "rrf_score": round(3.0 / 11, 6),
                        "dense_rank": 1,
                        "sparse_rank": None,
                    },
                    {
                        "chunk_id": "sparse",
                        "rrf_score": round(0.5 / 11, 6),
                        "dense_rank": None,
                        "sparse_rank": 1,
                    },
                ],
                "weights": {"dense": 3.0, "sparse": 0.5, "k": 10},
            },
        )
        self.assertFalse(retrieval.degraded)

    def test_retrieve_returns_no_results_when_both_searches_are_empty(
        self,
    ) -> None:
        self.dense.search.return_value = []
        self.sparse.search.return_value = []

        results, debug_info, retrieval = self.retriever.retrieve(
            "query", debug=True
        )

        self.assertEqual(results, [])
        self.assertEqual(
            debug_info,
            {
                "top_dense_ids": [],
                "top_sparse_ids": [],
                "fused_ranking": [],
                "weights": {"dense": 1.0, "sparse": 1.0, "k": 10},
            },
        )
        self.assertFalse(retrieval.degraded)
        self.assertEqual(retrieval.executed_mode, "hybrid")

    def test_dense_failure_falls_back_to_sparse_and_marks_degradation(
        self,
    ) -> None:
        self.dense.search.side_effect = DenseRetrievalUnavailable("offline")
        self.sparse.search.return_value = [
            ("sparse-1", 2.0, {"doc_id": "doc", "content": "keyword match"})
        ]

        results, _, retrieval = self.retriever.retrieve("keyword")

        self.assertEqual([result.chunk_id for result in results], ["sparse-1"])
        self.assertEqual(retrieval.executed_mode, "sparse_only")
        self.assertTrue(retrieval.degraded)
        self.assertEqual(retrieval.warnings, ["dense_unreachable"])

    def test_sparse_missing_falls_back_to_dense_and_marks_degradation(
        self,
    ) -> None:
        self.dense.search.return_value = [
            ("dense-1", 0.9, {"doc_id": "doc", "content": "semantic match"})
        ]
        self.sparse.search.side_effect = SparseIndexMissingError("not built")

        results, _, retrieval = self.retriever.retrieve("semantic")

        self.assertEqual([result.chunk_id for result in results], ["dense-1"])
        self.assertEqual(retrieval.executed_mode, "dense_only")
        self.assertTrue(retrieval.degraded)
        self.assertEqual(retrieval.warnings, ["sparse_index_missing"])

    def test_both_legs_unavailable_raise_structured_failure(self) -> None:
        self.dense.search.side_effect = DenseRetrievalUnavailable("offline")
        self.sparse.search.side_effect = SparseIndexMissingError("not built")

        with self.assertRaises(RetrievalUnavailableError) as error:
            self.retriever.retrieve("query")

        self.assertEqual(error.exception.dense_status, "unreachable")
        self.assertEqual(error.exception.sparse_status, "missing_index")
        self.assertIn("dense: unreachable", str(error.exception))
        self.assertIn("sparse: missing_index", str(error.exception))

    def test_strict_policy_rejects_degraded_fallback(self) -> None:
        self.dense.search.side_effect = DenseCollectionMissing(
            "missing collection"
        )
        self.sparse.search.return_value = [
            ("sparse-1", 2.0, {"doc_id": "doc", "content": "keyword match"})
        ]

        with self.assertRaises(RetrievalUnavailableError) as error:
            self.retriever.retrieve("keyword", policy="strict")

        self.assertEqual(error.exception.dense_status, "collection_missing")
        self.assertEqual(error.exception.sparse_status, "ok")

    def test_sparse_index_load_error_is_degraded_not_empty(self) -> None:
        self.dense.search.return_value = [
            ("dense-1", 0.9, {"doc_id": "doc", "content": "semantic match"})
        ]
        self.sparse.search.side_effect = SparseIndexUnavailableError(
            "corrupt index"
        )

        results, _, retrieval = self.retriever.retrieve("semantic")

        self.assertEqual([result.chunk_id for result in results], ["dense-1"])
        self.assertEqual(retrieval.warnings, ["sparse_index_unavailable"])


if __name__ == "__main__":
    unittest.main()
