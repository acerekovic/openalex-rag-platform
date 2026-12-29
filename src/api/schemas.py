"""Pydantic request and response models used by the HTTP API."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.inference.schemas import CitedAnswer


class HealthResponse(BaseModel):
    """Health and backend readiness status returned by the service."""

    status: Literal["ok", "degraded", "unhealthy"] = "ok"
    version: str = "0.1.0"
    qdrant_status: Literal["ok", "unavailable", "not_checked"] = "not_checked"
    dense_status: Literal["ok", "unavailable"] = "unavailable"
    sparse_status: Literal["ok", "unavailable"] = "unavailable"


class DocumentChunk(BaseModel):
    """Plain-text document chunk and its source metadata."""

    chunk_id: str
    doc_id: str
    content: str
    section_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    """Query text and retrieval options accepted by the API."""

    query: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    top_k: int = Field(default=15, ge=1, le=100)
    retrieval_mode: Literal["hybrid", "one_hop"] = "hybrid"
    debug: bool = False
    generate: bool = False
    retrieval_policy: Literal["best_effort", "strict"] = "best_effort"


class RetrievedChunk(BaseModel):
    """Retrieved chunk data returned for a query."""

    chunk_id: str
    doc_id: str
    content: str
    section_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None


class RetrievalMetadata(BaseModel):
    """Requested and executed retrieval mode and any degraded status."""

    requested_mode: Literal["hybrid", "one_hop"]
    policy: Literal["best_effort", "strict"]
    executed_mode: Literal[
        "hybrid",
        "dense_only",
        "sparse_only",
        "one_hop",
    ]
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Retrieval results, optional generated answer, and debug metadata."""

    query: str
    results: list[RetrievedChunk] = Field(default_factory=list)
    answer: Optional[CitedAnswer] = None
    debug_info: Optional[dict[str, Any]] = None
    retrieval: RetrievalMetadata
