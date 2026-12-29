"""Tests for downloading resumable OpenAlex work samples."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts import download_openalex_sample
from scripts.download_openalex_sample import download_snapshot, fetch_papers


@patch("scripts.download_openalex_sample.Works")
def test_fetch_papers_always_filters_for_works_with_abstracts(
    mock_works: MagicMock,
) -> None:
    """Always apply the OpenAlex abstract filter before paginating results."""
    search_query = mock_works.return_value.search.return_value
    filtered_query = search_query.filter.return_value
    filtered_query.paginate.return_value = [[{"id": "W1"}]]

    papers = fetch_papers(
        "retrieval augmented generation",
        limit=1,
        per_page=1,
    )

    mock_works.return_value.search.assert_called_once_with(
        "retrieval augmented generation"
    )
    search_query.filter.assert_called_once_with(has_abstract=True)
    filtered_query.paginate.assert_called_once_with(
        method="page",
        per_page=1,
        n_max=1,
    )
    assert papers == [{"id": "W1"}]


def test_fetch_papers_rejects_invalid_limits() -> None:
    """Reject invalid query limits before making an API request."""
    with pytest.raises(ValueError, match="limit must be positive"):
        fetch_papers("RAG", limit=0)


@patch("scripts.download_openalex_sample.download_snapshot")
@patch("scripts.download_openalex_sample._configure_openalex")
def test_main_defaults_to_20_000_works(
    mock_configure: MagicMock,
    mock_download: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Use the default corpus size when no --limit is given."""
    output_path = tmp_path / "works.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        ["download_openalex_sample.py", "--output", str(output_path)],
    )

    download_openalex_sample.main()

    mock_configure.assert_called_once_with()
    mock_download.assert_called_once_with(
        "retrieval-augmented generation",
        output_path,
        limit=10_000,
        per_page=100,
    )


def test_configure_openalex_sets_rate_limit_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configure API credentials and exponential backoff for rate limits."""
    config = SimpleNamespace(
        api_key=None,
        email=None,
        max_retries=0,
        retry_backoff_factor=0.0,
    )
    monkeypatch.setattr(download_openalex_sample, "config", config)
    monkeypatch.setenv("OPENALEX_API_KEY", "test-key")
    monkeypatch.setenv("OPENALEX_MAILTO", "test@example.com")

    download_openalex_sample._configure_openalex()

    assert config.api_key == "test-key"
    assert config.email == "test@example.com"
    assert config.max_retries == 5
    assert config.retry_backoff_factor == 2.0


@patch("scripts.download_openalex_sample.time.sleep")
@patch("scripts.download_openalex_sample.Works")
def test_download_snapshot_writes_pages_then_promotes_complete_file(
    mock_works: MagicMock,
    mock_sleep: MagicMock,
    tmp_path: Path,
) -> None:
    """Persist each API page and promote the completed partial snapshot."""
    query = mock_works.return_value.search.return_value
    filtered_query = query.filter.return_value
    filtered_query.paginate.return_value = [
        [{"id": "W1"}, {"id": "W2"}],
        [{"id": "W3"}],
    ]
    output_path = tmp_path / "works.jsonl"

    count = download_snapshot(
        "RAG",
        output_path,
        limit=3,
        per_page=2,
    )

    assert count == 3
    assert [
        json.loads(line)["id"]
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ] == ["W1", "W2", "W3"]
    assert not output_path.with_name("works.jsonl.partial").exists()
    assert not output_path.with_name("works.jsonl.partial.json").exists()
    filtered_query.paginate.assert_called_once_with(
        method="page",
        page=1,
        per_page=2,
        n_max=10_000,
    )
    mock_sleep.assert_called_once_with(download_openalex_sample.PAGE_DELAY_S)


@patch("scripts.download_openalex_sample.time.sleep")
@patch("scripts.download_openalex_sample.Works")
def test_download_snapshot_resumes_from_completed_pages(
    mock_works: MagicMock,
    mock_sleep: MagicMock,
    tmp_path: Path,
) -> None:
    """Resume a matching partial snapshot from its next API page."""
    output_path = tmp_path / "works.jsonl"
    partial_path = output_path.with_name("works.jsonl.partial")
    metadata_path = output_path.with_name("works.jsonl.partial.json")
    partial_path.write_text('{"id":"W1"}\n{"id":"W2"}\n', encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "search": "RAG",
                "limit": 3,
                "per_page": 2,
                "has_abstract": True,
                "last_completed_page": 1,
            }
        ),
        encoding="utf-8",
    )
    query = mock_works.return_value.search.return_value
    query.filter.return_value.paginate.return_value = [[{"id": "W3"}]]

    count = download_snapshot("RAG", output_path, limit=3, per_page=2)

    assert count == 3
    assert query.filter.return_value.paginate.call_args.kwargs == {
        "method": "page",
        "page": 2,
        "per_page": 2,
        "n_max": 9_998,
    }
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 3
    mock_sleep.assert_not_called()


@patch("scripts.download_openalex_sample.Works")
def test_download_snapshot_preserves_completed_pages_on_failure(
    mock_works: MagicMock,
    tmp_path: Path,
) -> None:
    """Keep earlier complete pages available if a later request fails."""
    query = mock_works.return_value.search.return_value

    def failing_pages(**_kwargs):
        """Yield one complete page and fail on the next page request.

        Args:
            _kwargs: Pagination options passed by the downloader.

        Yields:
            A complete first page before simulating a later API failure.

        Raises:
            RuntimeError: To simulate OpenAlex rejecting the next request.
        """
        del _kwargs
        yield [{"id": "W1"}, {"id": "W2"}]
        raise RuntimeError("rate limited")

    query.filter.return_value.paginate.side_effect = failing_pages
    output_path = tmp_path / "works.jsonl"

    with pytest.raises(RuntimeError, match="rate limited"):
        download_snapshot("RAG", output_path, limit=4, per_page=2)

    partial_path = output_path.with_name("works.jsonl.partial")
    assert partial_path.exists()
    assert len(partial_path.read_text(encoding="utf-8").splitlines()) == 2
    assert not output_path.exists()


@patch("scripts.download_openalex_sample.time.sleep")
@patch("scripts.download_openalex_sample.Works")
def test_download_snapshot_skips_duplicate_work_ids_between_pages(
    mock_works: MagicMock,
    mock_sleep: MagicMock,
    tmp_path: Path,
) -> None:
    """Avoids duplicate works when API result ordering shifts between pages."""
    query = mock_works.return_value.search.return_value
    query.filter.return_value.paginate.return_value = [
        [{"id": "https://openalex.org/W1"}, {"id": "https://openalex.org/W2"}],
        [{"id": "https://openalex.org/W2"}, {"id": "https://openalex.org/W3"}],
    ]
    output_path = tmp_path / "works.jsonl"

    count = download_snapshot("RAG", output_path, limit=3, per_page=2)

    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert count == 3
    assert [record["id"] for record in records] == [
        "https://openalex.org/W1",
        "https://openalex.org/W2",
        "https://openalex.org/W3",
    ]
    mock_sleep.assert_called_once_with(download_openalex_sample.PAGE_DELAY_S)
