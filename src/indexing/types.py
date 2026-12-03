from dataclasses import dataclass


@dataclass(frozen=True)
class IndexingResult:
    status: str = "success"
    indexed_documents: int = 0
    total_chunks: int = 0
