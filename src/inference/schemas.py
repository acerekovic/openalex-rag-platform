from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str = Field(min_length=1)


class CitedAnswer(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
