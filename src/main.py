"""Create and configure the FastAPI application."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from fastapi import FastAPI
from fastapi.responses import FileResponse
from qdrant_client import QdrantClient

from src.api.routes import router
from src.core.config import Settings, get_settings
from src.inference.ollama import OllamaProvider
from src.inference.service import AnswerGenerator
from src.inference.types import GenerationProvider
from src.retrieval.dense import DenseEncoder, DenseRetriever
from src.retrieval.graph import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import SparseIndexUnavailableError, SparseRetriever

logger = logging.getLogger(__name__)


@dataclass
class RetrievalState:
    """Tracks readiness and initialization errors for retrieval backends."""

    dense_ready: bool
    sparse_ready: bool
    dense_error: str | None = None
    sparse_error: str | None = None


def create_app(
    settings: Settings | None = None,
    qdrant_client_factory: Callable[[], QdrantClient] | None = None,
    encoder_factory: Callable[[str], DenseEncoder] | None = None,
    generation_provider: GenerationProvider | None = None,
) -> FastAPI:
    """Create the API application with optional injectable dependencies.

    Args:
        settings: Application settings; defaults to environment-based settings.
        qdrant_client_factory: Optional factory for a Qdrant client.
        encoder_factory: Optional factory for the dense encoder.
        generation_provider: Optional provider for answer generation.

    Returns:
        The configured FastAPI application.
    """
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """Initializes retrieval resources and closes them at application exit.

        Args:
            app: FastAPI application whose state receives initialized services.

        Yields:
            Control to the running application after startup completes.
        """
        logger.info(
            "Ollama config at startup: base_url=%r model=%r timeout_s=%r",
            app_settings.ollama_base_url,
            app_settings.ollama_model,
            app_settings.generation_timeout_s,
        )
        if qdrant_client_factory is not None:
            qdrant_client = qdrant_client_factory()
        else:
            qdrant_client = QdrantClient(
                url=app_settings.qdrant_url,
                timeout=app_settings.qdrant_timeout_s,
            )

        dense_retriever = None
        sparse_retriever = None
        encoder = None
        state = RetrievalState(dense_ready=False, sparse_ready=False)

        try:
            try:
                qdrant_client.get_collections()
                encoder_constructor = encoder_factory or DenseEncoder
                encoder = encoder_constructor(
                    app_settings.embedding_model_name
                )
                embeddings = encoder.encode(["startup warmup"])
                if not embeddings or not embeddings[0]:
                    raise RuntimeError(
                        "Dense encoder returned no embedding during startup."
                    )

                dense_retriever = DenseRetriever(
                    client=qdrant_client,
                    collection_name=app_settings.qdrant_collection_name,
                    encoder=encoder,
                )
                state.dense_ready = True
            except Exception as exc:
                state.dense_error = str(exc)
                logger.exception("Dense retrieval unavailable during startup")

            try:
                sparse_retriever = SparseRetriever(
                    index_path=app_settings.bm25_index_path
                )
                state.sparse_ready = sparse_retriever.reload()
                if not state.sparse_ready:
                    state.sparse_error = "Sparse index does not exist."
                    logger.warning("Sparse index is missing during startup")
            except SparseIndexUnavailableError as exc:
                state.sparse_error = str(exc)
                logger.warning(
                    "Sparse index unavailable during startup; "
                    "running without sparse"
                )

            if not state.dense_ready and not state.sparse_ready:
                raise RuntimeError(
                    "Neither dense nor sparse retrieval initialized "
                    "during startup."
                )

            app.state.settings = app_settings
            app.state.qdrant_client = qdrant_client
            app.state.dense_encoder = encoder
            app.state.sparse_retriever = sparse_retriever
            app.state.retrieval_state = state
            provider = generation_provider
            if (
                provider is None
                and app_settings.ollama_base_url
                and app_settings.ollama_model
            ):
                provider = OllamaProvider(
                    base_url=app_settings.ollama_base_url,
                    model=app_settings.ollama_model,
                    timeout_s=app_settings.generation_timeout_s,
                )
            app.state.answer_generator = (
                AnswerGenerator(provider) if provider is not None else None
            )
            app.state.hybrid_retriever = HybridRetriever(
                dense_retriever=dense_retriever,
                sparse_retriever=sparse_retriever,
                k=app_settings.rrf_k,
                dense_weight=app_settings.dense_weight,
                sparse_weight=app_settings.sparse_weight,
            )
            app.state.graph_store = Neo4jGraphStore.connect(
                uri=app_settings.neo4j_uri,
                username=app_settings.neo4j_username,
                password=app_settings.neo4j_password,
            )

            yield
        finally:
            graph_store = getattr(app.state, "graph_store", None)
            if graph_store is not None:
                graph_store.close()
            try:
                qdrant_client.close()
            except Exception:
                logger.exception(
                    "Failed to close Qdrant client during application shutdown"
                )

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        """Serves the local query interface.

        Returns:
            HTML response containing the application UI.
        """
        ui_path = Path(__file__).parent / "ui" / "index.html"
        return FileResponse(ui_path, media_type="text/html")

    return app


app = create_app()
