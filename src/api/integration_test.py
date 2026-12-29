"""Integration tests for API behavior with isolated storage adapters."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from src.core.config import Settings
from src.indexing.vector import DualIndexer
from src.main import create_app
from src.processing.documents import chunks_for_work, prepare_work
from src.retrieval.dense import DenseEncoder


class FixedEncoder(DenseEncoder):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.mark.integration
def test_batch_indexing_and_api_query_uses_isolated_stores_and_http_schema(
    tmp_path: Path,
) -> None:
    work = prepare_work(
        {
            "id": "https://openalex.org/W123",
            "title": "Hybrid Retrieval for Research Metadata",
            "publication_year": 2024,
            "abstract_inverted_index": {
                "This": [0],
                "work": [1],
                "combines": [2],
                "BM25": [3],
                "and": [4],
                "dense": [5],
                "retrieval.": [6],
            },
            "authorships": [
                {
                    "author": {
                        "id": "https://openalex.org/A1",
                        "display_name": "Ada Lovelace",
                    }
                }
            ],
            "topics": [],
            "referenced_works": [],
        }
    )
    bm25_index_path = tmp_path / "indexes" / "bm25.pkl"
    settings = Settings.model_validate(
        {
            "bm25_index_path": bm25_index_path,
            "qdrant_collection_name": "integration_docs",
            "embedding_model_name": "fixed-test-encoder",
        }
    )

    test_app = create_app(
        settings=settings,
        qdrant_client_factory=lambda: QdrantClient(":memory:"),
        encoder_factory=FixedEncoder,
    )
    with TestClient(test_app) as client:
        indexer = DualIndexer(
            qdrant_client=test_app.state.qdrant_client,
            dense_encoder=test_app.state.dense_encoder,
            bm25_index_path=bm25_index_path,
            collection_name="integration_docs",
        )
        index_response = indexer.run_chunks(chunks_for_work(work))
        assert index_response.status == "success"
        assert index_response.indexed_documents == 1
        assert index_response.total_chunks == 1
        assert bm25_index_path.is_file()
        assert test_app.state.sparse_retriever.reload()
        test_app.state.retrieval_state.sparse_ready = True
        points, next_offset = test_app.state.qdrant_client.scroll(
            collection_name="integration_docs",
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        assert next_offset is None
        assert {point.payload["chunk_id"] for point in points} == {"W123#c000"}

        query_response = client.post(
            "/query",
            json={
                "query": "What combines BM25 and dense retrieval?",
                "top_k": 2,
            },
        )

    assert query_response.status_code == 200
    body = query_response.json()
    assert body["query"] == "What combines BM25 and dense retrieval?"
    assert body["retrieval"] == {
        "requested_mode": "hybrid",
        "policy": "best_effort",
        "executed_mode": "hybrid",
        "degraded": False,
        "warnings": [],
    }
    assert "W123#c000" in {result["chunk_id"] for result in body["results"]}
    assert any(
        "BM25 and dense retrieval" in result["content"]
        for result in body["results"]
    )
    result = next(item for item in body["results"] if item["doc_id"] == "W123")
    assert (
        result["metadata"]["title"] == "Hybrid Retrieval for Research Metadata"
    )
    assert result["metadata"]["authors"] == [
        {"id": "https://openalex.org/A1", "name": "Ada Lovelace"}
    ]
    assert result["metadata"]["publication_year"] == 2024
    assert (
        "This work combines BM25 and dense retrieval."
        in result["metadata"]["abstract"]
    )
