"""Validated answer and citation models used by generation providers."""

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Citation referencing a retrieved chunk by its ID."""

    chunk_id: str = Field(min_length=1)


class CitedAnswer(BaseModel):
    """Generated answer text, supporting citations, and abstention status."""

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
