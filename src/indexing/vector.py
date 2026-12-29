"""Index document chunks in Qdrant and a persisted BM25 store."""

from __future__ import annotations

import os
import pickle
import tempfile
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointIdsList,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from src.api.schemas import DocumentChunk
from src.core.config import get_settings
from src.indexing.types import IndexingResult
from src.processing.documents import MarkdownChunker
from src.retrieval.dense import DenseEncoder
from src.retrieval.sparse import tokenize


class DualIndexer:
    """Index document chunks in Qdrant and BM25."""

    def __init__(
        self,
        qdrant_client: QdrantClient | None = None,
        dense_encoder: DenseEncoder | None = None,
        chunker: MarkdownChunker | None = None,
        bm25_index_path: Path | str | None = None,
        collection_name: str | None = None,
    ) -> None:
        """Initializes the indexer and its storage dependencies.

        Args:
            qdrant_client: Optional Qdrant client instance.
            dense_encoder: Optional encoder used to create dense vectors.
            chunker: Optional Markdown chunker used by file-based indexing.
            bm25_index_path: Optional destination for the persisted BM25 index.
            collection_name: Optional Qdrant collection name.
        """
        self.chunker = chunker
        self.encoder = dense_encoder or DenseEncoder()
        self.bm25_index_path = (
            Path(bm25_index_path)
            if bm25_index_path is not None
            else get_settings().bm25_index_path
        )
        self.collection_name = (
            collection_name
            if collection_name is not None
            else get_settings().qdrant_collection_name
        )
        self.qdrant_url = (
            get_settings().qdrant_url if qdrant_client is None else ""
        )
        self._qdrant_client = qdrant_client

    @property
    def client(self) -> QdrantClient:
        """Returns the lazily initialized Qdrant client."""
        if self._qdrant_client is None:
            self._qdrant_client = QdrantClient(url=self.qdrant_url)
        return self._qdrant_client

    def _discover_files(
        self, file_paths: list[str] | None = None
    ) -> list[Path]:
        """Resolve explicitly supplied Markdown files.

        Args:
            file_paths: Paths to include, or ``None`` if none were supplied.

        Returns:
            Existing files from the supplied paths.
        """
        if not file_paths:
            return []
        return [Path(path) for path in file_paths if Path(path).is_file()]

    def _build_sparse_index(
        self, chunks: list[DocumentChunk]
    ) -> dict[str, object]:
        """Build a BM25 index payload without publishing it.

        Args:
            chunks: Document chunks to index.

        Returns:
            BM25 model, chunk IDs, and serialized chunk payloads.
        """
        corpus_tokens = [tokenize(c.content) for c in chunks]
        bm25 = BM25Okapi(corpus_tokens)
        return {
            "bm25": bm25,
            "chunk_ids": [c.chunk_id for c in chunks],
            "payloads": [c.model_dump() for c in chunks],
        }

    def _stage_sparse_index(self, chunks: list[DocumentChunk]) -> Path:
        """Serialize a new BM25 index to a temporary file.

        Args:
            chunks: Document chunks to index.

        Returns:
            Path to the staged index file.
        """
        self.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.bm25_index_path.parent,
                prefix=f".{self.bm25_index_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as index_file:
                temp_path = Path(index_file.name)
                pickle.dump(self._build_sparse_index(chunks), index_file)
            return temp_path
        except Exception:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
            raise

    def _publish_sparse_index(self, staged_path: Path) -> None:
        """Atomically replace the persisted BM25 index.

        Args:
            staged_path: Path to the staged index file.
        """
        os.replace(staged_path, self.bm25_index_path)

    def _index_sparse(self, chunks: list[DocumentChunk]) -> None:
        """Build and persist a BM25 index over the chunks.

        Args:
            chunks: Document chunks to index.
        """
        staged_path = self._stage_sparse_index(chunks)
        try:
            self._publish_sparse_index(staged_path)
        finally:
            if staged_path.exists():
                staged_path.unlink()

    def _scroll_point_ids(self) -> set[str]:
        """Return IDs of all points in the configured Qdrant collection."""
        point_ids: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            point_ids.update(str(point.id) for point in points)
            if offset is None:
                return point_ids

    def _index_dense(
        self, chunks: list[DocumentChunk], force_reindex: bool = False
    ) -> set[str]:
        """Upsert dense vectors and identify obsolete points when reindexing.

        Args:
            chunks: Document chunks to encode and upsert.
            force_reindex: Whether to identify old points absent from the input.

        Returns:
            IDs of points that should be removed after the upsert.
        """
        contents = [c.content for c in chunks]
        embeddings = self.encoder.encode(contents)

        dim = len(embeddings[0]) if embeddings else 384

        # Ensure collection exists
        collections_res = self.client.get_collections()
        existing = {c.name for c in collections_res.collections}
        old_point_ids = (
            self._scroll_point_ids()
            if force_reindex and self.collection_name in existing
            else set()
        )

        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

        points: list[PointStruct] = []
        for chunk, vec in zip(chunks, embeddings):
            # Deterministic UUID from chunk_id ensures updates are idempotent
            pt_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            points.append(
                PointStruct(
                    id=pt_id,
                    vector=vec,
                    payload=chunk.model_dump(),
                )
            )

        # Upsert in batches of 64
        batch_size = 64
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
        new_point_ids = {str(point.id) for point in points}
        return old_point_ids - new_point_ids

    def _delete_points(self, point_ids: set[str]) -> None:
        """Delete Qdrant points by ID.

        Args:
            point_ids: IDs of points to delete.
        """
        if point_ids:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=sorted(point_ids)),
            )

    def run(
        self,
        file_paths: list[str] | None = None,
        force_reindex: bool = False,
    ) -> IndexingResult:
        """Read Markdown files, chunk them, and update both indexes.

        Args:
            file_paths: Markdown file paths to index.
            force_reindex: Whether to remove old points absent from the input.

        Returns:
            Result describing the indexing operation.
        """
        files = self._discover_files(file_paths)
        if not files:
            return IndexingResult(
                status="no_documents_found",
                indexed_documents=0,
                total_chunks=0,
            )

        all_chunks: list[DocumentChunk] = []
        chunker = self.chunker or MarkdownChunker()
        for f in files:
            chunks = chunker.chunk_file(f)
            all_chunks.extend(chunks)

        return self.run_chunks(
            all_chunks,
            indexed_documents=len(files),
            force_reindex=force_reindex,
        )

    def run_chunks(
        self,
        chunks: list[DocumentChunk],
        indexed_documents: int | None = None,
        force_reindex: bool = False,
    ) -> IndexingResult:
        """Index preprocessed chunks into dense and sparse stores.

        Args:
            chunks: Chunks to index.
            indexed_documents: Number of source documents represented by chunks.
            force_reindex: Whether to remove old points absent from the input.

        Returns:
            Result describing the indexing operation.
        """
        document_count = (
            indexed_documents
            if indexed_documents is not None
            else len({chunk.doc_id for chunk in chunks})
        )
        if not chunks:
            return IndexingResult(
                status="empty_documents"
                if document_count
                else "no_documents_found",
                indexed_documents=document_count,
                total_chunks=0,
            )

        staged_sparse_path = self._stage_sparse_index(chunks)
        try:
            obsolete_point_ids = self._index_dense(
                chunks,
                force_reindex=force_reindex,
            )
            self._publish_sparse_index(staged_sparse_path)
            self._delete_points(obsolete_point_ids)
        finally:
            if staged_sparse_path.exists():
                staged_sparse_path.unlink()

        return IndexingResult(
            status="success",
            indexed_documents=document_count,
            total_chunks=len(chunks),
        )
