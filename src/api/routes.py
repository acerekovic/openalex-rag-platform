from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse

from src.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrievalMetadata,
    RetrievedChunk,
)
from src.inference.service import AnswerGenerationError
from src.retrieval.graph import GraphRetrievalUnavailableError
from src.retrieval.hybrid import HybridRetriever, RetrievalUnavailableError

router = APIRouter()
logger = logging.getLogger(__name__)


def get_hybrid_retriever(request: Request) -> HybridRetriever:
    """Get the retriever initialized during application startup.

    Args:
        request: Current API request.

    Returns:
        Application's hybrid retriever.
    """
    return request.app.state.hybrid_retriever


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request, response: Response) -> HealthResponse:
    """Report retrieval readiness and verify initialized dense storage.

    Args:
        request: Current API request.
        response: Response whose status code is set based on readiness.

    Returns:
        Health status for the API and retrieval backends.
    """
    state = request.app.state.retrieval_state
    dense_ready = state.dense_ready
    qdrant_status = "not_checked"
    if dense_ready:
        try:
            collections = request.app.state.qdrant_client.get_collections().collections
            qdrant_status = "ok"
            collection_name = request.app.state.settings.qdrant_collection_name
            if not any(collection.name == collection_name for collection in collections):
                dense_ready = False
                logger.warning(
                    "Configured Qdrant collection is missing",
                    extra={"collection_name": collection_name},
                )
        except Exception:
            logger.exception("Qdrant readiness check failed")
            dense_ready = False
            qdrant_status = "unavailable"

    sparse_ready = state.sparse_ready
    available_backends = sum((dense_ready, sparse_ready))
    if available_backends == 0:
        status = "unhealthy"
        response.status_code = 503
    elif available_backends == 1:
        status = "degraded"
    else:
        status = "ok"

    return HealthResponse(
        status=status,
        version=request.app.state.settings.app_version,
        qdrant_status=qdrant_status,
        dense_status="ok" if dense_ready else "unavailable",
        sparse_status="ok" if sparse_ready else "unavailable",
    )


@router.get("/health/live")
def liveness_check() -> dict[str, str]:
    """Report that the API process is responsive without probing dependencies.

    Returns:
        A status mapping indicating that the process is alive.
    """
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse)
def query_documents(
    body: QueryRequest,
    response: Response,
    request: Request,
    retriever: Annotated[HybridRetriever, Depends(get_hybrid_retriever)],
) -> QueryResponse | JSONResponse:
    """Retrieve relevant chunks through hybrid, or one-hop search.

    Args:
        body: Query text and retrieval options.
        response: HTTP response used to report the retrieval status.
        request: Current API request, used to access application resources.
        retriever: Hybrid retriever supplied by FastAPI dependency injection.

    Returns:
        Query results or an error response if retrieval is unavailable.
    """
    if body.retrieval_mode == "one_hop":
        graph_store = request.app.state.graph_store
        try:
            graph_results = graph_store.retrieve(body.query, top_k=body.top_k)
        except GraphRetrievalUnavailableError as exc:
            logger.exception("Graph retrieval unavailable")
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "5"},
                content={
                    "error": {
                        "code": "GRAPH_RETRIEVAL_UNAVAILABLE",
                        "message": str(exc),
                        "retryable": True,
                    }
                },
            )
        results = [
            RetrievedChunk(
                chunk_id=f"{doc_id}#one_hop",
                doc_id=doc_id,
                content=metadata.get("abstract") or metadata.get("title") or "",
                metadata=metadata,
                score=score,
            )
            for doc_id, score, metadata in graph_results
        ]
        debug_info = None
        retrieval = RetrievalMetadata(
            requested_mode="one_hop",
            policy=body.retrieval_policy,
            executed_mode="one_hop",
        )
    else:
        try:
            results, debug_info, retrieval = retriever.retrieve(
                query=body.query,
                top_k=body.top_k,
                debug=body.debug,
                policy=body.retrieval_policy,
            )
        except RetrievalUnavailableError as e:
            logger.error(
                "Retrieval unavailable",
                extra={
                    "dense_status": e.dense_status,
                    "sparse_status": e.sparse_status,
                    "retrieval_policy": body.retrieval_policy,
                },
            )
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "5"},
                content={
                    "error": {
                        "code": "RETRIEVAL_UNAVAILABLE",
                        "message": "No retrieval backend is available under the requested policy.",
                        "retryable": True,
                        "details": {
                            "dense_status": e.dense_status,
                            "sparse_status": e.sparse_status,
                        },
                    }
                },
            )

    if retrieval.degraded:
        response.headers["X-Retrieval-Degraded"] = "true"
        response.headers["X-Retrieval-Degraded-Reason"] = ",".join(retrieval.warnings)
        logger.warning(
            "Retrieval running in degraded mode",
            extra={
                "warnings": retrieval.warnings,
                "executed_mode": retrieval.executed_mode,
            },
        )

    answer = None
    if body.generate:
        answer_generator = request.app.state.answer_generator
        if answer_generator is None:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "code": "ANSWER_GENERATION_NOT_CONFIGURED",
                        "message": (
                            "Answer generation requires OLLAMA_BASE_URL and "
                            "OLLAMA_MODEL configuration."
                        ),
                        "retryable": False,
                    }
                },
            )
        try:
            answer = answer_generator.generate(body.query, results)
        except AnswerGenerationError:
            logger.exception(
                "Answer generation failed",
                extra={"retrieved_chunk_count": len(results)},
            )
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "code": "ANSWER_GENERATION_FAILED",
                        "message": "The answer provider failed to produce a valid cited answer.",
                        "retryable": True,
                    }
                },
            )

    return QueryResponse(
        query=body.query,
        results=results,
        answer=answer,
        debug_info=debug_info,
        retrieval=retrieval,
    )
