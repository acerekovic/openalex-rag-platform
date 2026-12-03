from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from pathlib import Path
from typing import Any

from src.api.schemas import RetrievedChunk
from src.core.config import get_settings
from src.evaluation.metrics import EvaluationExample, evaluate_rankings
from src.inference.ollama import OllamaProvider
from src.inference.service import AnswerGenerationError, AnswerGenerator
from src.retrieval.dense import DenseRetriever
from src.retrieval.graph import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import SparseRetriever

logger = logging.getLogger(__name__)


def load_dataset(path: Path) -> tuple[list[EvaluationExample], list[dict[str, Any]]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    examples = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Each evaluation row must be an object.")
        query = row.get("query")
        relevant = row.get("relevant_work_ids")
        if (
            not isinstance(query, str)
            or not query.strip()
            or not isinstance(relevant, list)
            or not relevant
            or any(not isinstance(work_id, str) or not work_id for work_id in relevant)
        ):
            raise ValueError(
                "Each row needs a query and non-empty relevant_work_ids list."
            )
        expected_terms = row.get("expected_answer_terms", [])
        if not isinstance(expected_terms, list) or any(
            not isinstance(term, str) or not term.strip() for term in expected_terms
        ):
            raise ValueError("expected_answer_terms must be a list of non-empty strings.")
        canonical_relevant = [_canonical_work_id(work_id) for work_id in relevant]
        if any(not re.fullmatch(r"W\d+", work_id) for work_id in canonical_relevant):
            raise ValueError("relevant_work_ids must be valid OpenAlex Work IDs.")
        if len(set(canonical_relevant)) != len(canonical_relevant):
            raise ValueError("relevant_work_ids must not contain duplicate work IDs.")
        examples.append(
            EvaluationExample(query=query, relevant_chunk_ids=canonical_relevant)
        )
    return examples, records


def _canonical_work_id(value: str) -> str:
    return value.rstrip("/").rsplit("/", 1)[-1]


def _as_retrieved_chunks(
    results: list[tuple[str, float, dict[str, Any]]],
) -> list[RetrievedChunk]:
    chunks = []
    for chunk_id, score, payload in results:
        doc_id = _canonical_work_id(str(payload.get("doc_id", chunk_id)))
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {
                key: payload[key]
                for key in (
                    "title",
                    "authors",
                    "publication_year",
                    "abstract",
                    "source",
                    "cited_by_count",
                )
                if key in payload
            }
        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                content=str(
                    payload.get("content")
                    or f"# {payload.get('title', '')}\n\n{payload.get('abstract', '')}"
                ),
                section_path=payload.get("section_path", []),
                score=score,
                metadata=metadata,
            )
        )
    return chunks


def _estimated_cost_usd(
    input_text: str,
    output_text: str,
    input_rate: float,
    output_rate: float,
) -> dict[str, Any]:
    input_tokens = max(1, len(input_text) // 4)
    output_tokens = max(1, len(output_text) // 4)
    cost = (
        input_tokens * input_rate + output_tokens * output_rate
    ) / 1_000_000
    return {
        "input_tokens_estimate": input_tokens,
        "output_tokens_estimate": output_tokens,
        "estimated_cost_usd": round(cost, 8),
    }


def evaluate(
    dataset_path: Path,
    top_k: int = 5,
    generate_answers: bool = False,
) -> dict[str, Any]:
    examples, records = load_dataset(dataset_path)
    if generate_answers and any(not row.get("expected_answer_terms") for row in records):
        raise ValueError(
            "Each evaluation row needs non-empty expected_answer_terms "
            "when answer generation is enabled."
        )
    settings = get_settings()
    dense = DenseRetriever(collection_name=settings.qdrant_collection_name)
    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=SparseRetriever(index_path=settings.bm25_index_path),
        k=settings.rrf_k,
        dense_weight=settings.dense_weight,
        sparse_weight=settings.sparse_weight,
    )
    graph = Neo4jGraphStore.connect(
        uri=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
    )
    generator: AnswerGenerator | None = None
    if generate_answers:
        model = settings.ollama_model
        base_url = settings.ollama_base_url
        if not model or not base_url:
            graph.close()
            raise ValueError("Set OLLAMA_BASE_URL and OLLAMA_MODEL to evaluate answers.")
        generator = AnswerGenerator(
            OllamaProvider(
                base_url=base_url,
                model=model,
                timeout_s=settings.generation_timeout_s,
            )
        )

    def retrieve_hybrid(query: str) -> list[tuple[str, float, dict[str, Any]]]:
        chunks, _, _ = hybrid.retrieve(query, top_k=top_k, policy="strict")
        return [
            (chunk.chunk_id, chunk.score, chunk.model_dump())
            for chunk in chunks
        ]

    systems: dict[str, Any] = {
        "hybrid": retrieve_hybrid,
        "one_hop": lambda query: graph.retrieve(query, top_k=top_k),
    }
    results: dict[str, Any] = {}
    try:
        for system_name, retrieve in systems.items():
            rankings: list[list[str]] = []
            latencies_ms: list[float] = []
            answer_checks: list[dict[str, Any]] = []
            costs: list[dict[str, Any]] = []
            generation_latencies_ms: list[float] = []
            generation_failures = 0
            for row, example in zip(records, examples):
                started = time.perf_counter()
                raw_results = retrieve(example.query)
                latencies_ms.append((time.perf_counter() - started) * 1000)
                chunks = _as_retrieved_chunks(raw_results)
                ranking = list(dict.fromkeys(_canonical_work_id(chunk.doc_id) for chunk in chunks))
                rankings.append(ranking)

                if generator is not None:
                    generation_started = time.perf_counter()
                    try:
                        answer = generator.generate(example.query, chunks)
                    except AnswerGenerationError as exc:
                        generation_latency = (time.perf_counter() - generation_started) * 1000
                        generation_latencies_ms.append(generation_latency)
                        generation_failures += 1
                        logger.warning(
                            "Answer generation failed during evaluation",
                            extra={
                                "system": system_name,
                                "query": example.query,
                                "error": str(exc),
                            },
                        )
                        answer_checks.append(
                            {
                                "query": example.query,
                                "answer": None,
                                "correct": False,
                                "error": str(exc),
                                "generation_latency_ms": round(generation_latency, 3),
                            }
                        )
                        context = "\n".join(
                            chunk.content for chunk in chunks if chunk.content
                        )
                        costs.append(
                            _estimated_cost_usd(
                                f"{example.query}\n{context}",
                                "",
                                settings.llm_input_usd_per_1m_tokens,
                                settings.llm_output_usd_per_1m_tokens,
                            )
                        )
                        continue

                    generation_latency = (time.perf_counter() - generation_started) * 1000
                    generation_latencies_ms.append(generation_latency)
                    answer_text = answer.answer
                    expected_terms = row.get("expected_answer_terms", [])
                    normalized_answer = answer_text.casefold()
                    answer_checks.append(
                        {
                            "query": example.query,
                            "answer": answer_text,
                            "correct": bool(expected_terms)
                            and all(
                                isinstance(term, str) and term.casefold() in normalized_answer
                                for term in expected_terms
                            ),
                            "generation_latency_ms": round(generation_latency, 3),
                        }
                    )
                    context = "\n".join(
                        chunk.content for chunk in chunks if chunk.content
                    )
                    costs.append(
                        _estimated_cost_usd(
                            f"{example.query}\n{context}",
                            answer_text,
                            settings.llm_input_usd_per_1m_tokens,
                            settings.llm_output_usd_per_1m_tokens,
                        )
                    )

            measured = evaluate_rankings(examples, rankings, ks=[1, 3, 5, 10])
            for query_result, latency_ms in zip(measured["queries"], latencies_ms):
                query_result["latency_ms"] = round(latency_ms, 3)
            measured["latency_ms"] = {
                "mean": round(statistics.fmean(latencies_ms), 3),
                "p95": round(sorted(latencies_ms)[min(
                    len(latencies_ms) - 1,
                    int(0.95 * len(latencies_ms)),
                )], 3),
            }
            if generator is not None:
                measured["answer_correctness"] = (
                    sum(check["correct"] for check in answer_checks) / len(answer_checks)
                )
                measured["answer_checks"] = answer_checks
                measured["inference_cost"] = {
                    "method": (
                        "Character-count token estimate and configured per-token rates; "
                        "failed generations include estimated input cost only."
                    ),
                    "estimated_cost_usd": round(
                        sum(item["estimated_cost_usd"] for item in costs), 8
                    ),
                    "estimated_input_tokens": sum(
                        item["input_tokens_estimate"] for item in costs
                    ),
                    "estimated_output_tokens": sum(
                        item["output_tokens_estimate"] for item in costs
                    ),
                    "failed_generations": generation_failures,
                }
                measured["generation_latency_ms"] = {
                    "mean": round(statistics.fmean(generation_latencies_ms), 3),
                    "p95": round(sorted(generation_latencies_ms)[min(
                        len(generation_latencies_ms) - 1,
                        int(0.95 * len(generation_latencies_ms)),
                    )], 3),
                }
            results[system_name] = measured
    finally:
        graph.close()
    return {
        "dataset": str(dataset_path),
        "top_k": top_k,
        "answer_generation_enabled": generate_answers,
        "systems": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval systems over OpenAlex.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--generate-answers", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/latest_results.json"))
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    result = evaluate(args.dataset, top_k=args.top_k, generate_answers=args.generate_answers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
