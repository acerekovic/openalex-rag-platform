"""Result types returned by document indexing operations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class IndexingResult:
    """Summary of a document indexing operation."""

    status: str = "success"
    indexed_documents: int = 0
    total_chunks: int = 0
