"""Tests for API routes and application lifecycle handling."""

from __future__ import annotations

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.schemas import CitedAnswer, RetrievalMetadata, RetrievedChunk
from src.core.config import get_settings
from src.inference.schemas import Citation
from src.inference.service import AnswerGenerationError
from src.main import app


class TestApiRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self.patches = ExitStack()
        self.mock_qdrant_cls = self.patches.enter_context(
            patch("src.main.QdrantClient")
        )
        self.mock_qdrant_client = self.mock_qdrant_cls.return_value
        self.mock_qdrant_client.get_collections.return_value.collections = [
            SimpleNamespace(name=get_settings().qdrant_collection_name)
        ]

        self.mock_encoder_cls = self.patches.enter_context(
            patch("src.main.DenseEncoder")
        )
        self.mock_encoder = self.mock_encoder_cls.return_value
        self.mock_encoder.encode.return_value = [[0.1, 0.2, 0.3]]

        self.mock_sparse_cls = self.patches.enter_context(
            patch("src.main.SparseRetriever")
        )
        self.mock_sparse_cls.return_value.reload.return_value = True
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.patches.close()

    def test_health_check(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["qdrant_status"], "ok")
        self.assertEqual(data["dense_status"], "ok")
        self.assertEqual(data["sparse_status"], "ok")
        self.assertEqual(self.mock_qdrant_client.get_collections.call_count, 2)

    def test_root_serves_local_query_ui(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("OpenAlex Research Assistant", response.text)

    def test_health_check_reports_qdrant_unavailable(self) -> None:
        self.mock_qdrant_client.get_collections.side_effect = RuntimeError(
            "offline"
        )

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "degraded",
                "version": "0.1.0",
                "qdrant_status": "unavailable",
                "dense_status": "unavailable",
                "sparse_status": "ok",
            },
        )
        self.mock_qdrant_client.close.assert_not_called()

    def test_health_check_reports_missing_dense_collection_as_degraded(
        self,
    ) -> None:
        self.mock_qdrant_client.get_collections.return_value.collections = []

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertEqual(response.json()["qdrant_status"], "ok")
        self.assertEqual(response.json()["dense_status"], "unavailable")
        self.assertEqual(response.json()["sparse_status"], "ok")

    def test_health_check_is_unhealthy_when_no_backend_is_available(
        self,
    ) -> None:
        self.mock_qdrant_client.get_collections.side_effect = RuntimeError(
            "offline"
        )
        app.state.retrieval_state.sparse_ready = False

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "unhealthy")
        self.assertEqual(response.json()["dense_status"], "unavailable")
        self.assertEqual(response.json()["sparse_status"], "unavailable")

    def test_liveness_check_does_not_probe_dependencies(self) -> None:
        self.mock_qdrant_client.get_collections.side_effect = RuntimeError(
            "offline"
        )
        call_count = self.mock_qdrant_client.get_collections.call_count

        response = self.client.get("/health/live")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        self.assertEqual(
            self.mock_qdrant_client.get_collections.call_count, call_count
        )

    def test_markdown_ingest_endpoint_is_not_exposed(self) -> None:
        response = self.client.post("/ingest")

        self.assertEqual(response.status_code, 404)

    def test_query_documents(self) -> None:
        mock_retriever = MagicMock()
        mock_chunk = RetrievedChunk(
            chunk_id="doc1#c001",
            doc_id="doc1",
            content="Failover instructions",
            section_path=["Runbook"],
            score=0.033,
            dense_rank=1,
            sparse_rank=1,
        )
        mock_retriever.retrieve.return_value = (
            [mock_chunk],
            {"top_dense_ids": ["doc1#c001"], "top_sparse_ids": ["doc1#c001"]},
            RetrievalMetadata(
                requested_mode="hybrid",
                policy="best_effort",
                executed_mode="hybrid",
            ),
        )
        from src.api.routes import get_hybrid_retriever

        app.dependency_overrides[get_hybrid_retriever] = lambda: mock_retriever
        try:
            response = self.client.post(
                "/query",
                json={"query": "database failover", "top_k": 3, "debug": True},
            )
        finally:
            app.dependency_overrides.pop(get_hybrid_retriever, None)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["query"], "database failover")
        self.assertEqual(len(data["results"]), 1)
        self.assertEqual(data["results"][0]["chunk_id"], "doc1#c001")
        self.assertIsNotNone(data["debug_info"])
        self.assertEqual(data["retrieval"]["executed_mode"], "hybrid")
        self.assertFalse(data["retrieval"]["degraded"])
        self.assertIsNone(data["answer"])
        mock_retriever.retrieve.assert_called_once_with(
            query="database failover",
            top_k=3,
            debug=True,
            policy="best_effort",
        )

    def test_query_can_use_one_hop_graph_retrieval(self) -> None:
        mock_graph_store = MagicMock()
        mock_graph_store.retrieve.return_value = [
            (
                "W123",
                1.25,
                {
                    "title": "Graph Retrieval Study",
                    "abstract": "This work studies graph retrieval.",
                    "authors": [{"id": "A1", "name": "Ada Lovelace"}],
                    "publication_year": 2025,
                },
            )
        ]
        previous_graph_store = app.state.graph_store
        previous_generator = app.state.answer_generator
        app.state.graph_store = mock_graph_store
        mock_generator = MagicMock()
        mock_generator.generate.return_value = CitedAnswer(
            answer="This paper studies graph retrieval.",
            citations=[Citation(chunk_id="W123#one_hop")],
        )
        app.state.answer_generator = mock_generator
        try:
            response = self.client.post(
                "/query",
                json={
                    "query": "graph retrieval",
                    "retrieval_mode": "one_hop",
                    "generate": True,
                },
            )
        finally:
            app.state.graph_store = previous_graph_store
            app.state.answer_generator = previous_generator

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["retrieval"]["requested_mode"], "one_hop")
        self.assertEqual(data["retrieval"]["executed_mode"], "one_hop")
        self.assertEqual(data["results"][0]["chunk_id"], "W123#one_hop")
        self.assertEqual(
            data["results"][0]["content"], "This work studies graph retrieval."
        )
        self.assertEqual(
            data["results"][0]["metadata"]["title"], "Graph Retrieval Study"
        )
        self.assertEqual(
            data["answer"]["citations"], [{"chunk_id": "W123#one_hop"}]
        )
        mock_graph_store.retrieve.assert_called_once_with(
            "graph retrieval", top_k=15
        )
        generated_context = mock_generator.generate.call_args.args[1]
        self.assertEqual(generated_context[0].chunk_id, "W123#one_hop")

    def test_query_can_generate_a_cited_answer(self) -> None:
        from src.api.routes import get_hybrid_retriever

        mock_retriever = MagicMock()
        chunk = RetrievedChunk(
            chunk_id="doc1#c001",
            doc_id="doc1",
            content="Failover instructions",
        )
        mock_retriever.retrieve.return_value = (
            [chunk],
            None,
            RetrievalMetadata(
                requested_mode="hybrid",
                policy="best_effort",
                executed_mode="hybrid",
            ),
        )
        mock_generator = MagicMock()
        mock_generator.generate.return_value = CitedAnswer(
            answer="Follow the runbook.",
            citations=[Citation(chunk_id="doc1#c001")],
        )
        previous_generator = app.state.answer_generator
        app.state.answer_generator = mock_generator
        app.dependency_overrides[get_hybrid_retriever] = lambda: mock_retriever
        try:
            response = self.client.post(
                "/query",
                json={"query": "How do I fail over?", "generate": True},
            )
        finally:
            app.state.answer_generator = previous_generator
            app.dependency_overrides.pop(get_hybrid_retriever, None)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["answer"]["answer"], "Follow the runbook."
        )
        self.assertEqual(
            response.json()["answer"]["citations"],
            [{"chunk_id": "doc1#c001"}],
        )
        mock_generator.generate.assert_called_once_with(
            "How do I fail over?", [chunk]
        )

    def test_query_generation_requires_provider_configuration(self) -> None:
        from src.api.routes import get_hybrid_retriever

        previous_generator = app.state.answer_generator
        app.state.answer_generator = None
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = (
            [],
            None,
            RetrievalMetadata(
                requested_mode="hybrid",
                policy="best_effort",
                executed_mode="hybrid",
            ),
        )
        app.dependency_overrides[get_hybrid_retriever] = lambda: mock_retriever
        try:
            response = self.client.post(
                "/query",
                json={"query": "Explain this", "generate": True},
            )
        finally:
            app.state.answer_generator = previous_generator
            app.dependency_overrides.pop(get_hybrid_retriever, None)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["error"]["code"],
            "ANSWER_GENERATION_NOT_CONFIGURED",
        )

    def test_query_generation_reports_invalid_provider_output(self) -> None:
        from src.api.routes import get_hybrid_retriever

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = (
            [],
            None,
            RetrievalMetadata(
                requested_mode="hybrid",
                policy="best_effort",
                executed_mode="hybrid",
            ),
        )
        mock_generator = MagicMock()
        mock_generator.generate.side_effect = AnswerGenerationError(
            "invalid output"
        )
        previous_generator = app.state.answer_generator
        app.state.answer_generator = mock_generator
        app.dependency_overrides[get_hybrid_retriever] = lambda: mock_retriever
        try:
            response = self.client.post(
                "/query",
                json={"query": "Explain this", "generate": True},
            )
        finally:
            app.state.answer_generator = previous_generator
            app.dependency_overrides.pop(get_hybrid_retriever, None)

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["error"]["code"], "ANSWER_GENERATION_FAILED"
        )

    def test_query_rejects_empty_or_whitespace_only_query(self) -> None:
        for query in ("", " \t\n"):
            with self.subTest(query=repr(query)):
                response = self.client.post("/query", json={"query": query})
                self.assertEqual(response.status_code, 422)

    def test_query_rejects_top_k_outside_supported_range(self) -> None:
        for top_k in (0, 101):
            with self.subTest(top_k=top_k):
                response = self.client.post(
                    "/query",
                    json={"query": "replica failover", "top_k": top_k},
                )
                self.assertEqual(response.status_code, 422)

    def test_query_rejects_query_longer_than_supported_limit(self) -> None:
        response = self.client.post("/query", json={"query": "x" * 2001})

        self.assertEqual(response.status_code, 422)

    def test_query_marks_sparse_only_fallback_in_body_and_headers(self) -> None:
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = (
            [],
            None,
            RetrievalMetadata(
                requested_mode="hybrid",
                policy="best_effort",
                executed_mode="sparse_only",
                degraded=True,
                warnings=["dense_unreachable"],
            ),
        )
        from src.api.routes import get_hybrid_retriever

        app.dependency_overrides[get_hybrid_retriever] = lambda: mock_retriever
        try:
            response = self.client.post("/query", json={"query": "failover"})
        finally:
            app.dependency_overrides.pop(get_hybrid_retriever, None)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-retrieval-degraded"], "true")
        self.assertEqual(
            response.headers["x-retrieval-degraded-reason"],
            "dense_unreachable",
        )
        self.assertEqual(
            response.json()["retrieval"]["executed_mode"], "sparse_only"
        )
        self.assertTrue(response.json()["retrieval"]["degraded"])
        self.assertEqual(
            response.json()["retrieval"]["warnings"], ["dense_unreachable"]
        )

    def test_query_marks_dense_only_fallback_in_body_and_headers(self) -> None:
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = (
            [],
            None,
            RetrievalMetadata(
                requested_mode="hybrid",
                policy="best_effort",
                executed_mode="dense_only",
                degraded=True,
                warnings=["sparse_index_missing"],
            ),
        )
        from src.api.routes import get_hybrid_retriever

        app.dependency_overrides[get_hybrid_retriever] = lambda: mock_retriever
        try:
            response = self.client.post("/query", json={"query": "failover"})
        finally:
            app.dependency_overrides.pop(get_hybrid_retriever, None)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-retrieval-degraded"], "true")
        self.assertEqual(
            response.headers["x-retrieval-degraded-reason"],
            "sparse_index_missing",
        )
        self.assertEqual(
            response.json()["retrieval"]["executed_mode"], "dense_only"
        )
        self.assertTrue(response.json()["retrieval"]["degraded"])
        self.assertEqual(
            response.json()["retrieval"]["warnings"],
            ["sparse_index_missing"],
        )

    def test_strict_query_returns_structured_503_and_retry_after(self) -> None:
        from src.api.routes import get_hybrid_retriever
        from src.retrieval.hybrid import RetrievalUnavailableError

        mock_retriever = MagicMock()
        mock_retriever.retrieve.side_effect = RetrievalUnavailableError(
            "unreachable",
            "missing_index",
        )
        app.dependency_overrides[get_hybrid_retriever] = lambda: mock_retriever
        try:
            response = self.client.post(
                "/query",
                json={"query": "failover", "retrieval_policy": "strict"},
            )
        finally:
            app.dependency_overrides.pop(get_hybrid_retriever, None)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], "5")
        self.assertEqual(
            response.json(),
            {
                "error": {
                    "code": "RETRIEVAL_UNAVAILABLE",
                    "message": (
                        "No retrieval backend is available under the "
                        "requested policy."
                    ),
                    "retryable": True,
                    "details": {
                        "dense_status": "unreachable",
                        "sparse_status": "missing_index",
                    },
                }
            },
        )
        mock_retriever.retrieve.assert_called_once_with(
            query="failover",
            top_k=15,
            debug=False,
            policy="strict",
        )

    def test_retrieval_dependencies_are_initialized_once_at_startup(
        self,
    ) -> None:
        self.mock_qdrant_cls.assert_called_once()
        self.mock_encoder_cls.assert_called_once_with(
            get_settings().embedding_model_name
        )
        self.mock_encoder.encode.assert_called_once_with(["startup warmup"])
        self.mock_sparse_cls.assert_called_once_with(
            index_path=get_settings().bm25_index_path
        )
        self.mock_sparse_cls.return_value.reload.assert_called_once_with()
        self.assertIs(
            app.state.hybrid_retriever.dense_retriever.client,
            self.mock_qdrant_client,
        )
        self.assertIs(
            app.state.hybrid_retriever.dense_retriever.encoder,
            self.mock_encoder,
        )


class TestApplicationLifespan(unittest.TestCase):
    def test_startup_uses_sparse_when_qdrant_is_unavailable(self) -> None:
        with patch("src.main.QdrantClient") as mock_qdrant_cls:
            mock_qdrant_cls.return_value.get_collections.side_effect = (
                RuntimeError("offline")
            )
            with patch("src.main.SparseRetriever") as mock_sparse_cls:
                mock_sparse_cls.return_value.reload.return_value = True

                with TestClient(app):
                    self.assertFalse(
                        app.state.retrieval_state.dense_ready
                    )
                    self.assertTrue(
                        app.state.retrieval_state.sparse_ready
                    )
                    self.assertIsNone(
                        app.state.hybrid_retriever.dense_retriever
                    )

        mock_qdrant_cls.return_value.close.assert_called_once_with()

    def test_startup_fails_and_closes_client_when_model_warmup_fails(
        self,
    ) -> None:
        with patch("src.main.QdrantClient") as mock_qdrant_cls:
            with patch("src.main.DenseEncoder") as mock_encoder_cls:
                mock_encoder_cls.return_value.encode.side_effect = RuntimeError(
                    "model error"
                )
                with patch("src.main.SparseRetriever") as mock_sparse_cls:
                    mock_sparse_cls.return_value.reload.return_value = False

                    with self.assertRaisesRegex(
                        RuntimeError, "Neither dense nor sparse"
                    ):
                        with TestClient(app):
                            pass

        mock_qdrant_cls.return_value.get_collections.assert_called_once_with()
        mock_qdrant_cls.return_value.close.assert_called_once_with()

    def test_startup_continues_when_sparse_index_is_unusable(self) -> None:
        from src.retrieval.sparse import SparseIndexUnavailableError

        with patch("src.main.QdrantClient") as mock_qdrant_cls:
            with patch("src.main.DenseEncoder"):
                with patch("src.main.SparseRetriever") as mock_sparse_cls:
                    mock_sparse_cls.return_value.reload.side_effect = (
                        SparseIndexUnavailableError("corrupt index")
                    )

                    with TestClient(app):
                        pass

        mock_sparse_cls.return_value.reload.assert_called_once_with()
        mock_qdrant_cls.return_value.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
