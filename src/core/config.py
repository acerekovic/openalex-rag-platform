"""Application settings loaded from environment variables and .env files."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General
    app_name: str = "openalex-rag-platform"
    app_version: str = "0.1.0"
    environment: str = "development"

    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent.parent
    bm25_index_path: Path = Path("data/index/bm25.pkl")

    # Qdrant Vector Store
    qdrant_url: str = "http://localhost:6333"
    qdrant_timeout_s: int = 5
    qdrant_collection_name: str = "openalex_works"
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # Answer generation (optional)
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    generation_timeout_s: float = 30.0

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "openalex-local-only"
    llm_input_usd_per_1m_tokens: float = 0.0
    llm_output_usd_per_1m_tokens: float = 0.0

    # Hybrid Retrieval (RRF)
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0


@lru_cache
def get_settings() -> Settings:
    """Returns the cached application settings instance.

    Returns:
        Settings loaded from the process environment and configured env file.
    """
    return Settings()
