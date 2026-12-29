"""Run dense, sparse, and hybrid retrieval against labeled queries."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from src.core.config import get_settings
from src.evaluation.metrics import (
    EvaluationExample,
    evaluate_rankings,
    load_eval_dataset,
)
from src.indexing.vector import DualIndexer
from src.processing.documents import MarkdownChunker
from src.retrieval.dense import DenseEncoder, DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import SparseRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def file_sha256(path: Path) -> str:
    """Calculates the SHA-256 digest of a file.

    Args:
        path: File to read.

    Returns:
        The lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def project_relative_path(path: Path) -> str:
    """Returns a project-relative path when the target is inside the project.

    Args:
        path: Path to render.

    Returns:
        A POSIX project-relative path, or the resolved absolute path otherwise.
    """
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def run_evaluation(
    examples: list[EvaluationExample],
    dense_retriever: DenseRetriever,
    sparse_retriever: SparseRetriever,
    hybrid_retriever: HybridRetriever,
    ks: list[int],
) -> dict[str, Any]:
    """Evaluate dense, sparse, and hybrid retrieval against the same examples.

    Args:
        examples: Evaluation queries and relevance judgments.
        dense_retriever: Dense vector retriever to evaluate.
        sparse_retriever: BM25 retriever to evaluate.
        hybrid_retriever: Hybrid retriever to evaluate.
        ks: Unique positive result cutoffs for the metrics.

    Returns:
        Metrics for each retrieval mode.

    Raises:
        ValueError: If ``ks`` is empty or contains invalid cutoffs.
        RuntimeError: If hybrid retrieval unexpectedly degrades.
    """
    if not ks or any(k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("ks must contain unique positive integers.")
    candidate_count = max(ks)
    rankings: dict[str, list[list[str]]] = {
        "dense": [],
        "sparse": [],
        "hybrid": [],
    }

    for example in examples:
        rankings["dense"].append(
            [
                chunk_id
                for chunk_id, _, _ in dense_retriever.search(
                    example.query,
                    top_k=candidate_count,
                )
            ]
        )
        rankings["sparse"].append(
            [
                chunk_id
                for chunk_id, _, _ in sparse_retriever.search(
                    example.query,
                    top_k=candidate_count,
                )
            ]
        )
        hybrid_results, _, metadata = hybrid_retriever.retrieve(
            example.query,
            top_k=candidate_count,
            policy="strict",
        )
        if metadata.degraded:
            raise RuntimeError(
                "Hybrid retrieval unexpectedly degraded for query: "
                f"{example.query!r}"
            )
        rankings["hybrid"].append(
            [result.chunk_id for result in hybrid_results]
        )

    return {
        mode: evaluate_rankings(examples, mode_rankings, ks)
        for mode, mode_rankings in rankings.items()
    }


def build_evaluation_report(
    examples: list[EvaluationExample],
    corpus_dir: Path,
    qdrant_client: QdrantClient,
    encoder: DenseEncoder,
    bm25_index_path: Path,
    collection_name: str,
    rrf_k: int,
    dense_weight: float,
    sparse_weight: float,
    ks: list[int],
) -> dict[str, Any]:
    """Build isolated indexes from a fixed corpus and evaluate retrieval modes.

    Args:
        examples: Evaluation queries and relevance judgments.
        corpus_dir: Directory containing Markdown corpus files.
        qdrant_client: Qdrant client for the isolated dense index.
        encoder: Dense encoder used to create document vectors.
        bm25_index_path: Destination for the isolated BM25 index.
        collection_name: Name of the isolated Qdrant collection.
        rrf_k: RRF smoothing constant.
        dense_weight: Weight assigned to dense ranking.
        sparse_weight: Weight assigned to sparse ranking.
        ks: Unique positive result cutoffs for the metrics.

    Returns:
        Corpus details and evaluation metrics for each retrieval mode.

    Raises:
        ValueError: If no corpus files exist, cutoffs are invalid, or labels
            refer to chunks missing from the corpus.
        RuntimeError: If either index cannot be created or loaded.
    """
    if not ks or any(k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("ks must contain unique positive integers.")

    corpus_files = sorted(corpus_dir.glob("**/*.md"))
    if not corpus_files:
        raise ValueError(f"No Markdown corpus files found under {corpus_dir}.")

    chunker = MarkdownChunker()
    corpus_chunks = [
        chunk for path in corpus_files for chunk in chunker.chunk_file(path)
    ]
    corpus_chunk_ids = {chunk.chunk_id for chunk in corpus_chunks}
    missing_ids = sorted(
        {
            chunk_id
            for example in examples
            for chunk_id in example.relevant_chunk_ids
            if chunk_id not in corpus_chunk_ids
        }
    )
    if missing_ids:
        raise ValueError(
            "Evaluation labels refer to chunk IDs missing from the corpus: "
            + ", ".join(missing_ids)
        )

    indexer = DualIndexer(
        qdrant_client=qdrant_client,
        dense_encoder=encoder,
        chunker=chunker,
        bm25_index_path=bm25_index_path,
        collection_name=collection_name,
    )
    indexing_result = indexer.run(
        file_paths=[str(path) for path in corpus_files],
        force_reindex=True,
    )
    if indexing_result.status != "success":
        raise RuntimeError(
            f"Failed to index evaluation corpus: {indexing_result.status}"
        )

    sparse_retriever = SparseRetriever(index_path=bm25_index_path)
    if not sparse_retriever.reload():
        raise RuntimeError(
            f"Sparse evaluation index was not created at {bm25_index_path}."
        )
    dense_retriever = DenseRetriever(
        client=qdrant_client,
        collection_name=collection_name,
        encoder=encoder,
    )
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
    )

    return {
        "corpus_file_count": len(corpus_files),
        "indexed_chunk_count": indexing_result.total_chunks,
        "corpus_manifest": [
            {
                "path": path.relative_to(corpus_dir).as_posix(),
                "sha256": file_sha256(path),
            }
            for path in corpus_files
        ],
        "modes": run_evaluation(
            examples,
            dense_retriever,
            sparse_retriever,
            hybrid_retriever,
            ks,
        ),
    }


def git_revision() -> str | None:
    """Return the current Git revision when available.

    Returns:
        The revision hash, or ``None`` if it cannot be determined.
    """
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments for a baseline evaluation.

    Returns:
        The parsed dataset, corpus, metric cutoff, and output options.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate dense, sparse, and hybrid retrieval against "
            "labeled queries."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="JSON file containing query and relevant_chunk_ids records.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help=(
            "Markdown corpus directory to index into isolated temporary stores."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 3, 5],
        help="Cutoffs for Recall@K, MRR@K, and nDCG@K (default: 1 3 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save the complete JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    """Runs a baseline evaluation and writes the configured report."""
    args = parse_args()
    if (
        not args.k
        or any(k < 1 for k in args.k)
        or len(set(args.k)) != len(args.k)
    ):
        raise SystemExit("--k values must be unique positive integers.")

    dataset_path = args.dataset.resolve()
    examples = load_eval_dataset(dataset_path)
    settings = get_settings()

    corpus_dir = args.corpus.resolve()
    qdrant_client = QdrantClient(":memory:")
    try:
        with tempfile.TemporaryDirectory(
            prefix="openalex-rag-eval-"
        ) as temp_dir:
            bm25_index_path = Path(temp_dir) / "bm25.pkl"
            evaluation = build_evaluation_report(
                examples,
                corpus_dir,
                qdrant_client,
                DenseEncoder(model_name=settings.embedding_model_name),
                bm25_index_path,
                "evaluation_docs",
                settings.rrf_k,
                settings.dense_weight,
                settings.sparse_weight,
                args.k,
            )
        report = {
            "git_revision": git_revision(),
            "dataset": project_relative_path(dataset_path),
            "dataset_sha256": file_sha256(dataset_path),
            "corpus": project_relative_path(corpus_dir),
            "query_count": len(examples),
            "qdrant": "in-memory",
            "collection": "evaluation_docs",
            "embedding_model": settings.embedding_model_name,
            "runtime": {
                "python": platform.python_version(),
                "sentence_transformers": importlib.metadata.version(
                    "sentence-transformers"
                ),
                "qdrant_client": importlib.metadata.version("qdrant-client"),
                "rank_bm25": importlib.metadata.version("rank-bm25"),
            },
            "chunk_size_chars": MarkdownChunker().max_chunk_chars,
            "chunk_overlap_chars": 0,
            "rrf": {
                "k": settings.rrf_k,
                "dense_weight": settings.dense_weight,
                "sparse_weight": settings.sparse_weight,
            },
            "cutoffs": args.k,
            "corpus_file_count": evaluation["corpus_file_count"],
            "indexed_chunk_count": evaluation["indexed_chunk_count"],
            "corpus_manifest": evaluation["corpus_manifest"],
            "modes": evaluation["modes"],
            "note": "Synthetic dataset; relevance labels were reviewed.",
        }
    finally:
        qdrant_client.close()

    output = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
