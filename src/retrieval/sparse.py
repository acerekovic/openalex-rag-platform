"""Sparse BM25 keyword retriever backed by a persisted pickle index."""

from __future__ import annotations

import heapq
import pickle
import re
from pathlib import Path
from threading import Lock
from typing import Any

from src.core.config import get_settings

SearchResult = tuple[str, float, dict[str, Any]]
_WORD_RE = re.compile(r"\w+")


class SparseIndexMissingError(RuntimeError):
    """Raised when the persisted sparse index has not been built."""


class SparseIndexUnavailableError(RuntimeError):
    """Raised when the persisted sparse index cannot be loaded or used."""


def tokenize(text: str) -> list[str]:
    """Extracts lowercase Unicode word-character tokens for BM25 matching.

    Splits on punctuation, hyphens, and contractions while keeping runs of
    letters, digits, and underscores intact.

    Args:
        text: Input text (Unicode str) to tokenize.

    Returns:
        Lowercase token strings, or an empty list if none match.
    """
    return _WORD_RE.findall(text.lower())


class SparseRetriever:
    """Searches a persisted BM25 keyword index.

    Attributes:
        index_path: Filesystem path to the serialized BM25 index file.
    """

    def __init__(self, index_path: Path | str | None = None) -> None:
        """Initializes the retriever.

        Args:
            index_path: Optional path to the BM25 index file. Falls back to
                ``get_settings().bm25_index_path`` when omitted.
        """
        self.index_path = (
            Path(index_path)
            if index_path is not None
            else get_settings().bm25_index_path
        )
        self._data: dict[str, Any] | None = None
        self._data_lock = Lock()

    def _read_index_file(self) -> dict[str, Any]:
        """Reads and validates the persisted BM25 index from disk.

        Returns:
            The deserialized index dictionary.

        Raises:
            SparseIndexMissingError: If the index file does not exist.
            SparseIndexUnavailableError: If the file cannot be unpickled or
                does not contain a dictionary.
        """
        if not self.index_path.exists():
            raise SparseIndexMissingError(
                f"Sparse index does not exist: {self.index_path}"
            )

        try:
            with self.index_path.open("rb") as index_file:
                data = pickle.load(index_file)
        except Exception as exc:
            raise SparseIndexUnavailableError(
                f"Failed to load sparse index: {self.index_path}"
            ) from exc

        if not isinstance(data, dict):
            raise SparseIndexUnavailableError(
                "Sparse index payload must be a dict."
            )
        return data

    def _load_index(self) -> dict[str, Any]:
        """Loads and caches the persisted BM25 index.

        Returns:
            The cached index dictionary.

        Raises:
            SparseIndexMissingError: If the index file does not exist.
            SparseIndexUnavailableError: If the index cannot be loaded.
        """
        if self._data is not None:
            return self._data

        with self._data_lock:
            if self._data is None:
                self._data = self._read_index_file()
            return self._data

    def reload(self) -> bool:
        """Atomically replaces the cached BM25 index from disk.

        Returns:
            True if the index was reloaded, or False if the file is missing.

        Raises:
            SparseIndexUnavailableError: If the index cannot be deserialized.
        """
        try:
            new_data = self._read_index_file()
        except SparseIndexMissingError:
            with self._data_lock:
                self._data = None
            return False

        with self._data_lock:
            self._data = new_data
        return True

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Searches the BM25 index for the top matching chunks.

        Args:
            query: Search query text.
            top_k: Maximum number of results to return.

        Returns:
            Tuples of ``(chunk_id, score, payload)`` ordered by descending
            BM25 score, containing only positive-scoring matches.

        Raises:
            SparseIndexMissingError: If the persisted index does not exist.
            SparseIndexUnavailableError: If the index is missing required data.
        """
        if top_k <= 0:
            return []

        data = self._load_index()
        bm25 = data.get("bm25")
        chunk_ids = data.get("chunk_ids") or []
        payloads = data.get("payloads") or []

        if not bm25 or not chunk_ids:
            raise SparseIndexUnavailableError(
                "Sparse index is missing BM25 data or chunk IDs."
            )

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)
        top_indices = heapq.nlargest(
            top_k, range(len(scores)), key=scores.__getitem__
        )

        results: list[SearchResult] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            payload = payloads[idx] if idx < len(payloads) else {}
            results.append((chunk_ids[idx], score, payload))

        return results
