"""Fuse dense and sparse search results for hybrid retrieval."""

from typing import Any, Literal, Optional

from src.api.schemas import RetrievalMetadata, RetrievedChunk
from src.core.config import get_settings
from src.retrieval.dense import (
    DenseCollectionMissing,
    DenseRetrievalUnavailable,
    DenseRetriever,
)
from src.retrieval.sparse import (
    SparseIndexMissingError,
    SparseIndexUnavailableError,
    SparseRetriever,
)


class RetrievalUnavailableError(RuntimeError):
    """Raised when policy does not allow serving a partial retrieval result."""

    def __init__(self, dense_status: str, sparse_status: str) -> None:
        """Initializes the error with each backend's availability status.

        Args:
            dense_status: Status reported by dense retrieval.
            sparse_status: Status reported by sparse retrieval.
        """
        super().__init__(
            "No permitted retrieval path is available "
            f"(dense: {dense_status}; sparse: {sparse_status})."
        )
        self.dense_status = dense_status
        self.sparse_status = sparse_status


def compute_rrf_scores(
    ranked_result_sets: list[tuple[list[str], float]],
    k: int = 60,
) -> dict[str, float]:
    """Compute Reciprocal Rank Fusion (RRF) scores across ranked lists.

    Notes:
        The RRF score is ``sum(weight / (k + rank))``, where rank is 1-based.

    Args:
        ranked_result_sets: Ranked IDs and their corresponding weights.
        k: Smoothing constant added to each rank.

    Returns:
        Mapping from result ID to its fused RRF score.
    """
    scores: dict[str, float] = {}

    for ranked_ids, weight in ranked_result_sets:
        for rank_0, doc_id in enumerate(ranked_ids):
            rank = rank_0 + 1
            reciprocal_rank = weight / (k + rank)
            scores[doc_id] = scores.get(doc_id, 0.0) + reciprocal_rank

    return scores


class HybridRetriever:
    """Combine dense and sparse rankings using Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: Optional[DenseRetriever],
        sparse_retriever: Optional[SparseRetriever],
        k: Optional[int] = None,
        dense_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
    ) -> None:
        """Initializes hybrid retrieval with its backends and RRF settings.

        Args:
            dense_retriever: Optional dense vector retriever.
            sparse_retriever: Optional sparse BM25 retriever.
            k: Optional RRF smoothing constant; defaults to settings.
            dense_weight: Optional dense contribution weight.
            sparse_weight: Optional sparse contribution weight.
        """
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        if k is None or dense_weight is None or sparse_weight is None:
            settings = get_settings()
            k = k if k is not None else settings.rrf_k
            dense_weight = (
                dense_weight
                if dense_weight is not None
                else settings.dense_weight
            )
            sparse_weight = (
                sparse_weight
                if sparse_weight is not None
                else settings.sparse_weight
            )

        self.k = k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        debug: bool = False,
        dense_weight_override: Optional[float] = None,
        sparse_weight_override: Optional[float] = None,
        policy: Literal["best_effort", "strict"] = "best_effort",
    ) -> tuple[
        list[RetrievedChunk], Optional[dict[str, Any]], RetrievalMetadata
    ]:
        """Retrieve and fuse dense and sparse results.

        Args:
            query: Search text.
            top_k: Maximum number of fused results to return.
            debug: Whether to include ranking details in the response.
            dense_weight_override: Optional weight overriding the dense setting.
            sparse_weight_override: Optional override for the sparse weight.
            policy: Behavior when a retrieval backend is unavailable.

        Returns:
            Retrieved chunks, optional debug details, and status metadata.

        Raises:
            RetrievalUnavailableError: If no permitted backend is available.
        """
        candidate_count = max(top_k * 3, 20)
        warnings: list[str] = []
        dense_status = (
            "ok" if self.dense_retriever is not None else "unavailable"
        )
        sparse_status = (
            "ok" if self.sparse_retriever is not None else "unavailable"
        )
        dense_candidates: list[tuple[str, float, dict[str, Any]]] = []
        sparse_candidates: list[tuple[str, float, dict[str, Any]]] = []

        if self.dense_retriever is None:
            warnings.append("dense_unavailable")
        else:
            try:
                dense_candidates = self.dense_retriever.search(
                    query, top_k=candidate_count
                )
            except DenseCollectionMissing:
                dense_status = "collection_missing"
                warnings.append("dense_collection_missing")
            except DenseRetrievalUnavailable:
                dense_status = "unreachable"
                warnings.append("dense_unreachable")

        if self.sparse_retriever is None:
            warnings.append("sparse_index_unavailable")
        else:
            try:
                sparse_candidates = self.sparse_retriever.search(
                    query, top_k=candidate_count
                )
            except SparseIndexMissingError:
                sparse_status = "missing_index"
                warnings.append("sparse_index_missing")
            except SparseIndexUnavailableError:
                sparse_status = "unavailable"
                warnings.append("sparse_index_unavailable")

        if (policy == "strict" and warnings) or (
            dense_status != "ok" and sparse_status != "ok"
        ):
            raise RetrievalUnavailableError(dense_status, sparse_status)

        executed_mode = (
            "hybrid"
            if not warnings
            else "dense_only"
            if dense_status == "ok"
            else "sparse_only"
        )
        retrieval_metadata = RetrievalMetadata(
            requested_mode="hybrid",
            policy=policy,
            executed_mode=executed_mode,
            degraded=bool(warnings),
            warnings=warnings,
        )

        w_dense = (
            dense_weight_override
            if dense_weight_override is not None
            else self.dense_weight
        )
        w_sparse = (
            sparse_weight_override
            if sparse_weight_override is not None
            else self.sparse_weight
        )

        dense_id_list = [item[0] for item in dense_candidates]
        sparse_id_list = [item[0] for item in sparse_candidates]

        # Rank maps (1-based)
        dense_rank_map = {
            item[0]: (idx + 1, item[1], item[2])
            for idx, item in enumerate(dense_candidates)
        }
        sparse_rank_map = {
            item[0]: (idx + 1, item[1], item[2])
            for idx, item in enumerate(sparse_candidates)
        }

        # 3. Compute explicit RRF
        rrf_inputs = [
            (dense_id_list, w_dense),
            (sparse_id_list, w_sparse),
        ]
        rrf_scores = compute_rrf_scores(rrf_inputs, k=self.k)

        # 4. Sort all candidates by descending RRF score
        sorted_doc_ids = sorted(
            rrf_scores.keys(), key=lambda did: rrf_scores[did], reverse=True
        )[:top_k]

        # 5. Build final structured results
        results: list[RetrievedChunk] = []
        for doc_id in sorted_doc_ids:
            score = rrf_scores[doc_id]

            dense_info = dense_rank_map.get(doc_id)
            sparse_info = sparse_rank_map.get(doc_id)

            dense_rank = dense_info[0] if dense_info else None
            dense_score = dense_info[1] if dense_info else None

            sparse_rank = sparse_info[0] if sparse_info else None
            sparse_score = sparse_info[1] if sparse_info else None

            # Retrieve payload from whichever retriever found it
            payload = (dense_info[2] if dense_info else None) or (
                sparse_info[2] if sparse_info else {}
            )

            results.append(
                RetrievedChunk(
                    chunk_id=doc_id,
                    doc_id=payload.get("doc_id", ""),
                    content=payload.get("content", ""),
                    section_path=payload.get("section_path", []),
                    score=round(score, 6),
                    dense_rank=dense_rank,
                    sparse_rank=sparse_rank,
                    dense_score=round(dense_score, 4)
                    if dense_score is not None
                    else None,
                    sparse_score=round(sparse_score, 4)
                    if sparse_score is not None
                    else None,
                    metadata=payload.get("metadata", {}),
                )
            )

        debug_info = None
        if debug:
            debug_info = {
                "top_dense_ids": dense_id_list[:5],
                "top_sparse_ids": sparse_id_list[:5],
                "fused_ranking": [
                    {
                        "chunk_id": r.chunk_id,
                        "rrf_score": r.score,
                        "dense_rank": r.dense_rank,
                        "sparse_rank": r.sparse_rank,
                    }
                    for r in results
                ],
                "weights": {"dense": w_dense, "sparse": w_sparse, "k": self.k},
            }

        return results, debug_info, retrieval_metadata
