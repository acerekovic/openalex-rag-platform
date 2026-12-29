"""Dense embedding and vector-search adapters backed by Qdrant."""

from __future__ import annotations

from threading import Lock
from typing import Any

from qdrant_client import QdrantClient

from src.core.config import get_settings


class DenseRetrievalUnavailable(RuntimeError):
    """Raised when the dense backend cannot serve a query."""


class DenseCollectionMissing(DenseRetrievalUnavailable):
    """Raised when the configured Qdrant collection does not exist."""


class DenseEncoder:
    """Encodes text into dense vector embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Create an encoder for the selected Sentence Transformers model.

        Args:
            model_name: Sentence Transformers model identifier.
        """
        self.model_name = model_name
        self._model: Any = None
        self._model_lock = Lock()

    @property
    def model(self) -> Any:
        """Return the lazily initialized Sentence Transformers model."""
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        self._model = SentenceTransformer(self.model_name)
                    except ImportError as e:
                        raise ImportError(
                            "sentence-transformers is required for "
                            "DenseEncoder. Install it via "
                            "`pip install sentence-transformers`."
                        ) from e
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts as dense vectors.

        Args:
            texts: Texts to encode.

        Returns:
            One embedding vector per input text.
        """
        if not texts:
            return []
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()


class DenseRetriever:
    """Search a Qdrant collection using dense embeddings."""

    def __init__(
        self,
        qdrant_url: str | None = None,
        client: QdrantClient | None = None,
        collection_name: str | None = None,
        encoder: DenseEncoder | None = None,
    ) -> None:
        """Initializes dense retrieval dependencies.

        Args:
            qdrant_url: Optional Qdrant URL, defaulting to application settings.
            client: Optional existing Qdrant client.
            collection_name: Optional collection name, defaulting to settings.
            encoder: Optional dense text encoder.
        """
        if client is None:
            settings = get_settings()
            qdrant_url = qdrant_url or settings.qdrant_url
        if collection_name is None:
            collection_name = get_settings().qdrant_collection_name

        self.qdrant_url = qdrant_url
        self._client = client
        self.collection_name = collection_name
        self.encoder = encoder or DenseEncoder()

    @property
    def client(self) -> QdrantClient:
        """Returns the lazily initialized Qdrant client."""
        if self._client is None:
            self._client = QdrantClient(url=self.qdrant_url)
        return self._client

    def search(
        self, query: str, top_k: int = 5
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Search the dense vector collection.

        Args:
            query: Search text.
            top_k: Maximum number of results to return.

        Returns:
            Tuples of chunk ID, similarity score, and chunk payload.

        Raises:
            DenseCollectionMissing: If the configured collection does not exist.
            DenseRetrievalUnavailable: If Qdrant cannot serve the search.
        """
        if not query.strip():
            return []

        try:
            collections_res = self.client.get_collections()
            existing = {c.name for c in collections_res.collections}
            if self.collection_name not in existing:
                raise DenseCollectionMissing(
                    f"Qdrant collection {self.collection_name!r} "
                    "does not exist."
                )
        except Exception as e:
            if isinstance(e, DenseRetrievalUnavailable):
                raise
            raise DenseRetrievalUnavailable(
                "Failed to connect to Qdrant or retrieve collections."
            ) from e

        query_vectors = self.encoder.encode([query])
        if not query_vectors:
            return []
        query_vector = query_vectors[0]

        try:
            res = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
            )
        except Exception as e:
            raise DenseRetrievalUnavailable(
                "Qdrant dense search failed."
            ) from e

        results: list[tuple[str, float, dict[str, Any]]] = []
        for point in res.points:
            payload = point.payload or {}
            chunk_id = str(payload.get("chunk_id", point.id))
            score = float(point.score) if point.score is not None else 0.0
            results.append((chunk_id, score, payload))

        return results
