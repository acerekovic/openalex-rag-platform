"""Tests for persisted BM25 index loading and sparse retrieval."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

from src.retrieval.sparse import (
    SparseIndexMissingError,
    SparseIndexUnavailableError,
    SparseRetriever,
    tokenize,
)


class FakeBM25:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.query_tokens: list[str] | None = None

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        self.query_tokens = query_tokens
        return self.scores


class TestTokenize(unittest.TestCase):
    def test_tokenize_lowercases_and_extracts_words_and_numbers(self) -> None:
        self.assertEqual(
            tokenize("PostgreSQL failover: ERR_CONNECTION_RESET, retry 10x!"),
            ["postgresql", "failover", "err_connection_reset", "retry", "10x"],
        )

class TestSparseRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.index_path = Path(self.temp_dir.name) / "bm25.pkl"
        self.retriever = SparseRetriever(index_path=self.index_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_search_ranks_positive_scores_and_limits_results(self) -> None:
        bm25 = FakeBM25([0.0, 2.5, 1.25, -0.5])
        first_payload = {"content": "best match"}
        self.retriever._data = {
            "bm25": bm25,
            "chunk_ids": ["zero", "best", "second", "negative"],
            "payloads": [
                None,
                first_payload,
                {"content": "next"},
                {"content": "negative"},
            ],
        }

        results = self.retriever.search("Patroni, FAILOVER!", top_k=2)

        self.assertEqual(
            results,
            [
                ("best", 2.5, first_payload),
                ("second", 1.25, {"content": "next"}),
            ],
        )
        self.assertEqual(bm25.query_tokens, ["patroni", "failover"])

    def test_search_uses_empty_payload_if_payload_is_missing(self) -> None:
        self.retriever._data = {
            "bm25": FakeBM25([1.0]),
            "chunk_ids": ["chunk-1"],
            "payloads": [],
        }

        self.assertEqual(self.retriever.search("query"), [("chunk-1", 1.0, {})])

    def test_search_returns_empty_when_no_scores_are_positive(self) -> None:
        self.retriever._data = {
            "bm25": FakeBM25([0.0, -0.25]),
            "chunk_ids": ["zero", "negative"],
            "payloads": [{}, {}],
        }

        self.assertEqual(self.retriever.search("query"), [])

    def test_search_returns_empty_for_query_without_tokens(self) -> None:
        bm25 = FakeBM25([1.0])
        self.retriever._data = {
            "bm25": bm25,
            "chunk_ids": ["chunk-1"],
            "payloads": [{}],
        }

        self.assertEqual(self.retriever.search("!!!"), [])
        self.assertIsNone(bm25.query_tokens)

    def test_search_raises_when_index_file_is_missing(self) -> None:
        with self.assertRaises(SparseIndexMissingError):
            self.retriever.search("query")

    def test_search_raises_for_incomplete_index_data(self) -> None:
        self.retriever._data = {"bm25": FakeBM25([1.0]), "chunk_ids": []}

        with self.assertRaises(SparseIndexUnavailableError):
            self.retriever.search("query")

    def test_reload_loads_index_file_for_search(self) -> None:
        index_data = {
            "bm25": FakeBM25([1.5]),
            "chunk_ids": ["new-chunk"],
            "payloads": [{"content": "newly ingested"}],
        }
        with self.index_path.open("wb") as index_file:
            pickle.dump(index_data, index_file)

        self.assertTrue(self.retriever.reload())
        self.assertEqual(
            self.retriever.search("query"),
            [("new-chunk", 1.5, {"content": "newly ingested"})],
        )

    def test_reload_missing_file_clears_previous_index(self) -> None:
        self.retriever._data = {
            "bm25": FakeBM25([1.0]),
            "chunk_ids": ["old-chunk"],
            "payloads": [{}],
        }

        self.assertFalse(self.retriever.reload())
        with self.assertRaises(SparseIndexMissingError):
            self.retriever.search("query")

    def test_reload_failure_preserves_previous_index(self) -> None:
        self.retriever._data = {
            "bm25": FakeBM25([1.0]),
            "chunk_ids": ["old-chunk"],
            "payloads": [{"content": "old index"}],
        }
        self.index_path.write_bytes(b"not a pickle")

        with self.assertRaises(SparseIndexUnavailableError) as error:
            self.retriever.reload()
        self.assertIsInstance(error.exception.__cause__, pickle.UnpicklingError)

        self.assertEqual(
            self.retriever.search("query"),
            [("old-chunk", 1.0, {"content": "old index"})],
        )


if __name__ == "__main__":
    unittest.main()
