import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from qdrant_client import QdrantClient

from src.api.schemas import RetrievalMetadata
from src.evaluation.metrics import EvaluationExample
from src.evaluation.retrieval_baseline import build_evaluation_report, run_evaluation
from src.evaluation.runner import _as_retrieved_chunks, evaluate
from src.inference.service import AnswerGenerationError


class FixedEncoder:
    def __init__(self, model_name: str = "test-encoder") -> None:
        self.model_name = model_name

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class TestRunEvaluation(unittest.TestCase):
    def test_graph_results_keep_work_metadata_for_answer_context(self) -> None:
        chunks = _as_retrieved_chunks(
            [
                (
                    "W123",
                    1.0,
                    {
                        "title": "Graph Retrieval",
                        "abstract": "A study of graph retrieval.",
                        "authors": [{"name": "Ada"}],
                        "publication_year": 2025,
                    },
                )
            ]
        )

        self.assertEqual(chunks[0].metadata["title"], "Graph Retrieval")
        self.assertEqual(chunks[0].metadata["abstract"], "A study of graph retrieval.")
        self.assertEqual(chunks[0].metadata["authors"], [{"name": "Ada"}])
        self.assertEqual(chunks[0].metadata["publication_year"], 2025)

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
            self.assertEqual(set(report["modes"]), {"dense", "sparse", "hybrid"})
            self.assertIn("recall@2", report["modes"]["hybrid"]["metrics"])
            self.assertIn("ndcg@2", report["modes"]["hybrid"]["metrics"])

    def test_comparison_report_records_latency_for_each_query_and_system(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "dataset.json"
            dataset_path.write_text(
                '[{"query":"Find the work","relevant_work_ids":["W1"]}]',
                encoding="utf-8",
            )
            settings = SimpleNamespace(
                qdrant_collection_name="test",
                bm25_index_path=Path(temp_dir) / "bm25.pkl",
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
            hybrid_retriever.retrieve.return_value = (
                [hybrid_chunk],
                None,
                None,
            )
            graph_store = MagicMock()
            graph_store.retrieve.return_value = [("W1", 1.0, {"title": "Relevant work"})]
            timer_values = iter([1.0, 1.125, 2.0, 2.5])

            with (
                patch("src.evaluation.runner.get_settings", return_value=settings),
                patch("src.evaluation.runner.DenseRetriever"),
                patch("src.evaluation.runner.SparseRetriever"),
                patch("src.evaluation.runner.HybridRetriever", return_value=hybrid_retriever),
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

        self.assertEqual(report["systems"]["hybrid"]["queries"][0]["latency_ms"], 125.0)
        self.assertEqual(report["systems"]["one_hop"]["queries"][0]["latency_ms"], 500.0)
        self.assertEqual(report["systems"]["hybrid"]["latency_ms"]["mean"], 125.0)
        self.assertEqual(report["systems"]["one_hop"]["latency_ms"]["mean"], 500.0)
        graph_store.close.assert_called_once()

    def test_answer_generation_failure_is_reported_without_aborting_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "dataset.json"
            dataset_path.write_text(
                '[{"query":"Find the work","relevant_work_ids":["W1"],'
                '"expected_answer_terms":["graph"]}]',
                encoding="utf-8",
            )
            settings = SimpleNamespace(
                qdrant_collection_name="test",
                bm25_index_path=Path(temp_dir) / "bm25.pkl",
                rrf_k=60,
                dense_weight=1.0,
                sparse_weight=1.0,
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="secret",
                ollama_model="test-model",
                ollama_base_url="http://localhost:11434",
                generation_timeout_s=30.0,
                llm_input_usd_per_1m_tokens=0.0,
                llm_output_usd_per_1m_tokens=0.0,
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
            graph_store.retrieve.return_value = [("W1", 1.0, {"title": "Relevant work"})]
            generator = MagicMock()
            generator.generate.side_effect = AnswerGenerationError(
                "A non-abstained answer must cite at least one retrieved chunk."
            )
            timer_values = iter(
                [
                    1.0, 1.1, 2.0, 2.2,
                    3.0, 3.1, 4.0, 4.2,
                ]
            )

            with (
                patch("src.evaluation.runner.get_settings", return_value=settings),
                patch("src.evaluation.runner.DenseRetriever"),
                patch("src.evaluation.runner.SparseRetriever"),
                patch("src.evaluation.runner.HybridRetriever", return_value=hybrid_retriever),
                patch(
                    "src.evaluation.runner.Neo4jGraphStore.connect",
                    return_value=graph_store,
                ),
                patch("src.evaluation.runner.AnswerGenerator", return_value=generator),
                patch("src.evaluation.runner.OllamaProvider"),
                patch(
                    "src.evaluation.runner.time.perf_counter",
                    side_effect=lambda: next(timer_values),
                ),
            ):
                report = evaluate(dataset_path, generate_answers=True)

        for system in ("hybrid", "one_hop"):
            result = report["systems"][system]
            self.assertEqual(result["query_count"], 1)
            self.assertEqual(result["answer_correctness"], 0.0)
            self.assertEqual(result["answer_checks"][0]["answer"], None)
            self.assertIn("must cite", result["answer_checks"][0]["error"])
            self.assertEqual(result["inference_cost"]["failed_generations"], 1)
            self.assertEqual(result["generation_latency_ms"]["mean"], 200.0)
        graph_store.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
