from __future__ import annotations

import pickle
import re
from pathlib import Path
from threading import Lock
from typing import Any

from src.core.config import get_settings


class SparseIndexMissingError(RuntimeError):
    """Raised when the persisted sparse index has not been built."""


class SparseIndexUnavailableError(RuntimeError):
    """Raised when the persisted sparse index cannot be loaded or used."""


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens.

    Args:
        text: Text to tokenize.

    Returns:
        Tokens for BM25 keyword matching.
    """
    return re.findall(r"\w+", text.lower())


class SparseRetriever:
    """Search a persisted BM25 keyword index."""

    def __init__(self, index_path: Path | str | None = None) -> None:
        self.index_path = (
            Path(index_path) if index_path is not None else get_settings().bm25_index_path
        )
        self._data: dict[str, Any] | None = None
        self._data_lock = Lock()

    def _load_index(self) -> dict[str, Any] | None:
        """Load and cache the persisted BM25 index.

        Returns:
            The loaded index data.

        Raises:
            SparseIndexMissingError: If the index file does not exist.
            SparseIndexUnavailableError: If the index cannot be deserialized.
        """
        with self._data_lock:
            if self._data is None:
                if not self.index_path.exists():
                    raise SparseIndexMissingError(
                        f"Sparse index does not exist: {self.index_path}"
                    )
                try:
                    with self.index_path.open("rb") as index_file:
                        self._data = pickle.load(index_file)
                except Exception as e:
                    raise SparseIndexUnavailableError(
                        f"Failed to load sparse index: {self.index_path}"
                    ) from e
            return self._data

    def reload(self) -> bool:
        """Atomically replace the in-memory BM25 index from disk.

        Returns:
            ``True`` if the index was loaded, or ``False`` if it does not exist.

        Raises:
            SparseIndexUnavailableError: If the index cannot be deserialized.
        """
        if not self.index_path.exists():
            with self._data_lock:
                self._data = None
            return False

        try:
            with self.index_path.open("rb") as index_file:
                new_data = pickle.load(index_file)
        except Exception as e:
            raise SparseIndexUnavailableError(
                f"Failed to load sparse index: {self.index_path}"
            ) from e

        with self._data_lock:
            self._data = new_data
        return True

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float, dict[str, Any]]]:
        """Search the BM25 index.

        Args:
            query: Search text.
            top_k: Maximum number of results to return.

        Returns:
            Tuples of chunk ID, BM25 score, and chunk payload.

        Raises:
            SparseIndexMissingError: If the persisted index does not exist.
            SparseIndexUnavailableError: If the index is unusable.
        """
        data = self._load_index()
        if not data:
            raise SparseIndexUnavailableError("Sparse index contains no searchable data.")

        bm25 = data.get("bm25")
        chunk_ids = data.get("chunk_ids", [])
        payloads = data.get("payloads", [])

        if not bm25 or not chunk_ids:
            raise SparseIndexUnavailableError("Sparse index is missing BM25 data or chunk IDs.")

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)

        # Sort candidate indices by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[tuple[str, float, dict[str, Any]]] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score > 0:
                payload = payloads[idx] if idx < len(payloads) else {}
                results.append((chunk_ids[idx], score, payload))

        return results
