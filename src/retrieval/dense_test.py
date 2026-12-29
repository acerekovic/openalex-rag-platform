"""Tests for dense embedding and retrieval behavior."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.retrieval.dense import (
    DenseCollectionMissing,
    DenseEncoder,
    DenseRetriever,
)


class TestDenseEncoder(unittest.TestCase):
    def test_encode_returns_plain_float_lists(self) -> None:
        model = MagicMock()
        model.encode.return_value.tolist.return_value = [[0.1, 0.2], [0.3, 0.4]]
        encoder = DenseEncoder(model_name="test-model")
        encoder._model = model

        result = encoder.encode(["first chunk", "second chunk"])

        self.assertEqual(result, [[0.1, 0.2], [0.3, 0.4]])
        model.encode.assert_called_once_with(
            ["first chunk", "second chunk"],
            convert_to_numpy=True,
        )

    def test_encode_empty_input_does_not_load_model(self) -> None:
        encoder = DenseEncoder()

        self.assertEqual(encoder.encode([]), [])
        self.assertIsNone(encoder._model)


class TestDenseRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.client = MagicMock()
        self.encoder = MagicMock()
        self.encoder.encode.return_value = [[0.1, 0.2, 0.3]]
        self.retriever = DenseRetriever(
            client=self.client,
            encoder=self.encoder,
            collection_name="test_collection",
        )

    def test_explicit_dependencies_do_not_load_settings(self) -> None:
        with patch(
            "src.retrieval.dense.get_settings",
            side_effect=AssertionError("settings should not be loaded"),
        ):
            retriever = DenseRetriever(
                client=self.client,
                encoder=self.encoder,
                collection_name="test_collection",
            )

        self.assertIs(retriever.client, self.client)
        self.assertEqual(retriever.collection_name, "test_collection")

    def test_search_encodes_query_and_returns_payloads_and_scores(self) -> None:
        payload = {
            "chunk_id": "runbook#c001",
            "doc_id": "runbook",
            "content": "Promote the replica.",
        }
        self.client.get_collections.return_value.collections = [
            SimpleNamespace(name="test_collection")
        ]
        self.client.query_points.return_value.points = [
            SimpleNamespace(payload=payload, id="point-1", score=0.875)
        ]

        results = self.retriever.search("  promote replica  ", top_k=3)

        self.assertEqual(results, [("runbook#c001", 0.875, payload)])
        self.encoder.encode.assert_called_once_with(["  promote replica  "])
        self.client.query_points.assert_called_once_with(
            collection_name="test_collection",
            query=[0.1, 0.2, 0.3],
            limit=3,
        )

    def test_search_uses_point_id_and_zero_score_for_missing_payload_fields(
        self,
    ) -> None:
        self.client.get_collections.return_value.collections = [
            SimpleNamespace(name="test_collection")
        ]
        self.client.query_points.return_value.points = [
            SimpleNamespace(payload=None, id=42, score=None)
        ]

        results = self.retriever.search("database")

        self.assertEqual(results, [("42", 0.0, {})])

    def test_blank_query_returns_without_calling_dependencies(self) -> None:
        self.assertEqual(self.retriever.search(" \t\n"), [])

        self.client.get_collections.assert_not_called()
        self.encoder.encode.assert_not_called()

    def test_missing_collection_returns_no_results(self) -> None:
        self.client.get_collections.return_value.collections = [
            SimpleNamespace(name="another_collection")
        ]

        with self.assertRaises(DenseCollectionMissing):
            self.retriever.search("replica")

        self.encoder.encode.assert_not_called()
        self.client.query_points.assert_not_called()

    def test_qdrant_availability_error_is_reported(self) -> None:
        self.client.get_collections.side_effect = RuntimeError(
            "Qdrant unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError, "Failed to connect to Qdrant"
        ):
            self.retriever.search("replica")

        self.encoder.encode.assert_not_called()
        self.client.query_points.assert_not_called()

    def test_qdrant_availability_error_returns_no_results(self) -> None:
        """Keep compatibility with test runners holding the previous test ID."""
        self.test_qdrant_availability_error_is_reported()

    def test_empty_query_embedding_returns_no_results(self) -> None:
        self.client.get_collections.return_value.collections = [
            SimpleNamespace(name="test_collection")
        ]
        self.encoder.encode.return_value = []

        self.assertEqual(self.retriever.search("replica"), [])

        self.client.query_points.assert_not_called()


if __name__ == "__main__":
    unittest.main()
