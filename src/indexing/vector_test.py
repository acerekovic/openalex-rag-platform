"""Tests for combined dense and sparse document indexing."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from importlib import resources
from pathlib import Path
from typing import Any
from unittest.mock import patch

from qdrant_client import QdrantClient
from qdrant_client.http.models import Record

from src.indexing.vector import DualIndexer
from src.processing.documents import MarkdownChunker
from src.retrieval.dense import DenseEncoder, DenseRetriever
from src.retrieval.sparse import SparseRetriever


def _required_payload(point: Record) -> dict[str, Any]:
    """Returns a Qdrant point payload, failing if the test data lacks one.

    Args:
        point: Qdrant point expected to contain a payload.

    Returns:
        The point's payload dictionary.

    Raises:
        AssertionError: If the point has no payload.
    """
    if point.payload is None:
        raise AssertionError("Expected indexed Qdrant point to have a payload.")
    return point.payload


class FakeDenseEncoder(DenseEncoder):
    """Creates deterministic vectors without loading sentence-transformers."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float]] = []
        for text in texts:
            # Generate deterministic pseudo-vector based on character codes
            val = float(sum(ord(c) for c in text[:20]) % 100) / 100.0
            vec = [val, 0.5, 0.25, 0.1]
            results.append(vec)
        return results


class TestDualIndexer(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

        testdata = resources.files("src.processing") / "testdata"
        self.doc1 = Path(str(testdata / "W1000000002.md"))
        self.doc2 = Path(str(testdata / "W1000000001.md"))

        # In-memory Qdrant and fake encoder
        self.qdrant_client = QdrantClient(":memory:")
        self.encoder = FakeDenseEncoder(dim=4)
        self.chunker = MarkdownChunker(max_chunk_chars=500)
        self.bm25_path = self.temp_path / "bm25.pkl"
        self.collection_name = "test_openalex_works"

        self.indexer = DualIndexer(
            qdrant_client=self.qdrant_client,
            dense_encoder=self.encoder,
            chunker=self.chunker,
            bm25_index_path=self.bm25_path,
            collection_name=self.collection_name,
        )

    def tearDown(self) -> None:
        self.qdrant_client.close()
        self.temp_dir.cleanup()

    def test_run_indexing_success(self) -> None:
        """Verifies DualIndexer builds both the BM25 index and Qdrant points."""
        response = self.indexer.run(file_paths=[str(self.doc1), str(self.doc2)])

        expected_chunks = {
            "W1000000002#c000": {
                "doc_id": "W1000000002",
                "content": (
                    "Dense embeddings capture semantic similarity, while "
                    "BM25 matches "
                    "important terms in work titles and abstracts."
                ),
                "section_path": ["Hybrid Retrieval for Research Metadata"],
            },
            "W1000000002#c001": {
                "doc_id": "W1000000002",
                "content": (
                    "Reciprocal rank fusion combines the dense and sparse "
                    "rankings into "
                    "one result list for comparison with graph-based retrieval."
                ),
                "section_path": [
                    "Hybrid Retrieval for Research Metadata",
                    "Evaluation",
                ],
            },
            "W1000000001#c000": {
                "doc_id": "W1000000001",
                "content": (
                    "This study examines how citation and authorship "
                    "relationships can "
                    "support retrieval across scholarly works."
                ),
                "section_path": ["Graph Retrieval for Scientific Literature"],
            },
            "W1000000001#c001": {
                "doc_id": "W1000000001",
                "content": (
                    "The experiment retrieves candidate works and expands "
                    "results "
                    "through related authors, topics, and citations.\n\n"
                    "```python\n"
                    "related_works = graph.neighbors(seed_work)\n"
                    "```"
                ),
                "section_path": [
                    "Graph Retrieval for Scientific Literature",
                    "Methods",
                ],
            },
            "W1000000001#c002": {
                "doc_id": "W1000000001",
                "content": (
                    "Graph expansion improves discovery when relevant works "
                    "share "
                    "meaningful relationships with the initial search results."
                ),
                "section_path": [
                    "Graph Retrieval for Scientific Literature",
                    "Results",
                ],
            },
        }

        self.assertEqual(response.status, "success")
        self.assertEqual(response.indexed_documents, 2)
        self.assertEqual(response.total_chunks, len(expected_chunks))

        # Verify sparse indexing preserved the exact expected document chunks.
        self.assertTrue(self.bm25_path.exists())
        sparse_retriever = SparseRetriever(index_path=self.bm25_path)
        sparse_hits = sparse_retriever.search("BM25", top_k=2)
        self.assertEqual(len(sparse_hits), 1)
        self.assertEqual(sparse_hits[0][0], "W1000000002#c000")
        self.assertEqual(
            {
                key: sparse_hits[0][2][key]
                for key in ("doc_id", "content", "section_path")
            },
            expected_chunks["W1000000002#c000"],
        )

        # Verify dense indexing populated the collection with these chunks.
        collections = self.qdrant_client.get_collections().collections
        self.assertTrue(
            any(c.name == self.collection_name for c in collections)
        )
        points, next_offset = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        self.assertIsNone(next_offset)
        dense_payloads = {
            _required_payload(point)["chunk_id"]: {
                key: _required_payload(point)[key]
                for key in ("doc_id", "content", "section_path")
            }
            for point in points
        }
        self.assertEqual(dense_payloads, expected_chunks)

        # Verify DenseRetriever returns chunks with their original payloads.
        dense_retriever = DenseRetriever(
            client=self.qdrant_client,
            encoder=self.encoder,
            collection_name=self.collection_name,
        )
        dense_hits = dense_retriever.search(
            "hybrid ranking", top_k=len(expected_chunks)
        )
        self.assertEqual(
            {
                chunk_id: {
                    key: payload[key]
                    for key in ("doc_id", "content", "section_path")
                }
                for chunk_id, _, payload in dense_hits
            },
            expected_chunks,
        )

    def test_run_chunks_indexes_preprocessed_chunks_without_markdown_files(
        self,
    ) -> None:
        chunks = [
            self.chunker.chunk_text(
                "# OpenAlex work\n\nA graph retrieval study.",
                doc_id="W123",
            )[0],
            self.chunker.chunk_text(
                "# Astrophysics note\n\nSolar corona observations.",
                doc_id="W124",
            )[0],
            self.chunker.chunk_text(
                "# Biology summary\n\nCell membrane transport.",
                doc_id="W125",
            )[0],
        ]

        response = self.indexer.run_chunks(chunks)

        self.assertEqual(response.status, "success")
        self.assertEqual(response.indexed_documents, 3)
        self.assertEqual(response.total_chunks, 3)
        sparse_hits = SparseRetriever(index_path=self.bm25_path).search(
            "retrieval", top_k=1
        )
        self.assertEqual(sparse_hits[0][0], "W123#c000")
        points, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        self.assertEqual(
            sorted(_required_payload(point)["chunk_id"] for point in points),
            ["W123#c000", "W124#c000", "W125#c000"],
        )

    def test_force_reindex(self) -> None:
        """Verifies force_reindex removes chunks absent from the new input."""
        self.indexer.run(file_paths=[str(self.doc1), str(self.doc2)])

        response = self.indexer.run(
            file_paths=[str(self.doc1)], force_reindex=True
        )

        self.assertEqual(response.status, "success")
        self.assertEqual(response.indexed_documents, 1)
        self.assertEqual(response.total_chunks, 2)

        dense_retriever = DenseRetriever(
            client=self.qdrant_client,
            encoder=self.encoder,
            collection_name=self.collection_name,
        )
        dense_hits = dense_retriever.search("hybrid", top_k=10)
        self.assertEqual(
            {chunk_id for chunk_id, _, _ in dense_hits},
            {"W1000000002#c000", "W1000000002#c001"},
        )

        self.assertTrue(self.bm25_path.exists())
        with self.bm25_path.open("rb") as index_file:
            sparse_index = pickle.load(index_file)
        self.assertEqual(
            sparse_index["chunk_ids"],
            ["W1000000002#c000", "W1000000002#c001"],
        )
        self.assertEqual(
            [payload["content"] for payload in sparse_index["payloads"]],
            [
                (
                    "Dense embeddings capture semantic similarity, while "
                    "BM25 matches "
                    "important terms in work titles and abstracts."
                ),
                (
                    "Reciprocal rank fusion combines the dense and sparse "
                    "rankings into "
                    "one result list for comparison with graph-based retrieval."
                ),
            ],
        )

    def test_reindexing_unchanged_corpus_preserves_qdrant_point_ids(
        self,
    ) -> None:
        self.indexer.run(file_paths=[str(self.doc1), str(self.doc2)])
        first_points, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        first_ids = {
            _required_payload(point)["chunk_id"]: point.id
            for point in first_points
        }

        self.indexer.run(
            file_paths=[str(self.doc1), str(self.doc2)],
            force_reindex=True,
        )
        second_points, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        second_ids = {
            _required_payload(point)["chunk_id"]: point.id
            for point in second_points
        }

        self.assertEqual(first_ids, second_ids)

    def test_sparse_build_failure_does_not_mutate_existing_indexes(
        self,
    ) -> None:
        self.indexer.run(file_paths=[str(self.doc1), str(self.doc2)])
        sparse_before = self.bm25_path.read_bytes()
        points_before, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        point_ids_before = {point.id for point in points_before}

        with patch.object(
            self.indexer,
            "_build_sparse_index",
            side_effect=RuntimeError("BM25 build failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "BM25 build failed"):
                self.indexer.run(
                    file_paths=[str(self.doc1)], force_reindex=True
                )

        self.assertEqual(self.bm25_path.read_bytes(), sparse_before)
        points_after, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        self.assertEqual({point.id for point in points_after}, point_ids_before)

    def test_dense_write_failure_preserves_sparse_index_and_can_be_retried(
        self,
    ) -> None:
        self.indexer.run(file_paths=[str(self.doc1), str(self.doc2)])
        sparse_before = self.bm25_path.read_bytes()
        new_doc = self.temp_path / "W1000000003.md"
        new_doc.write_text(
            "# New Work\n\nA safely staged research document.\n",
            encoding="utf-8",
        )
        original_upsert = self.qdrant_client.upsert

        def write_then_fail(**kwargs: Any) -> None:
            original_upsert(**kwargs)
            raise RuntimeError("Qdrant acknowledgement failed")

        with patch.object(
            self.qdrant_client, "upsert", side_effect=write_then_fail
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Qdrant acknowledgement failed"
            ):
                self.indexer.run(file_paths=[str(new_doc)], force_reindex=True)

        self.assertEqual(self.bm25_path.read_bytes(), sparse_before)
        points_after_failure, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        self.assertIn(
            "W1000000003#c000",
            {
                _required_payload(point)["chunk_id"]
                for point in points_after_failure
            },
        )
        self.assertIn(
            "W1000000002#c000",
            {
                _required_payload(point)["chunk_id"]
                for point in points_after_failure
            },
        )

        response = self.indexer.run(
            file_paths=[str(new_doc)], force_reindex=True
        )

        self.assertEqual(response.status, "success")
        points_after_retry, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        self.assertEqual(
            {
                _required_payload(point)["chunk_id"]
                for point in points_after_retry
            },
            {"W1000000003#c000"},
        )
        with self.bm25_path.open("rb") as index_file:
            sparse_index = pickle.load(index_file)
        self.assertEqual(sparse_index["chunk_ids"], ["W1000000003#c000"])
        self.assertIn(
            "safely staged research document",
            sparse_index["payloads"][0]["content"],
        )

    def test_sparse_publish_failure_can_be_recovered_by_retry(self) -> None:
        self.indexer.run(file_paths=[str(self.doc1), str(self.doc2)])
        sparse_before = self.bm25_path.read_bytes()
        new_doc = self.temp_path / "W1000000004.md"
        new_doc.write_text(
            "# Replacement\n\nNew indexed content.\n", encoding="utf-8"
        )

        with patch.object(
            self.indexer,
            "_publish_sparse_index",
            side_effect=RuntimeError("BM25 publish failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "BM25 publish failed"):
                self.indexer.run(file_paths=[str(new_doc)], force_reindex=True)

        self.assertEqual(self.bm25_path.read_bytes(), sparse_before)
        points_after_failure, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        failed_point_ids = {
            _required_payload(point)["chunk_id"]
            for point in points_after_failure
        }
        self.assertIn("W1000000004#c000", failed_point_ids)
        self.assertIn("W1000000002#c000", failed_point_ids)

        self.indexer.run(file_paths=[str(new_doc)], force_reindex=True)

        points_after_retry, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        self.assertEqual(
            {
                _required_payload(point)["chunk_id"]
                for point in points_after_retry
            },
            {"W1000000004#c000"},
        )
        with self.bm25_path.open("rb") as index_file:
            sparse_index = pickle.load(index_file)
        self.assertEqual(sparse_index["chunk_ids"], ["W1000000004#c000"])

    def test_no_documents_found(self) -> None:
        """Verifies graceful handling when file list is empty or nonexistent."""
        response = self.indexer.run(
            file_paths=[str(self.temp_path / "non_existent.md")]
        )

        self.assertEqual(response.status, "no_documents_found")
        self.assertEqual(response.indexed_documents, 0)
        self.assertEqual(response.total_chunks, 0)
        self.assertFalse(self.bm25_path.exists())
        self.assertFalse(
            any(
                collection.name == self.collection_name
                for collection in (
                    self.qdrant_client.get_collections().collections
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
