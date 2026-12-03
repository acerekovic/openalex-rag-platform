from typing import Any, Literal, Optional

try:
    from pydantic import BaseModel, Field
except ImportError:
    # Lightweight fallback for local development/testing without pydantic installed
    class BaseModel:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def model_dump(self) -> dict[str, Any]:
            return self.__dict__.copy()

        def __repr__(self) -> str:
            attrs = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
            return f"{self.__class__.__name__}({attrs})"

    def Field(default: Any = None, default_factory: Any = None, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        if default_factory is not None:
            return default_factory()
        return default

from src.inference.schemas import CitedAnswer


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unhealthy"] = "ok"
    version: str = "0.1.0"
    qdrant_status: Literal["ok", "unavailable", "not_checked"] = "not_checked"
    dense_status: Literal["ok", "unavailable"] = "unavailable"
    sparse_status: Literal["ok", "unavailable"] = "unavailable"


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    content: str
    section_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    top_k: int = Field(default=15, ge=1, le=100)
    retrieval_mode: Literal["hybrid", "one_hop"] = "hybrid"
    debug: bool = False
    generate: bool = False
    retrieval_policy: Literal["best_effort", "strict"] = "best_effort"


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    content: str
    section_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None


class RetrievalMetadata(BaseModel):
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
    query: str
    results: list[RetrievedChunk] = Field(default_factory=list)
    answer: Optional[CitedAnswer] = None
    debug_info: Optional[dict[str, Any]] = None
    retrieval: RetrievalMetadata
