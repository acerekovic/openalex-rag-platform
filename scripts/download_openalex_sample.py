"""Download a filtered OpenAlex work sample to a local JSONL file."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from pyalex import Works, config

DEFAULT_LIMIT = 10_000
OPENALEX_MAX_RETRIES = 5
OPENALEX_RETRY_BACKOFF_S = 2.0
DEFAULT_PER_PAGE = 100
MAX_PER_PAGE = 100
PAGE_DELAY_S = 1.0
MAX_PAGE_RESULTS = 10_000


def fetch_papers(
    search_term: str,
    limit: int = DEFAULT_LIMIT,
    per_page: int = DEFAULT_PER_PAGE,
) -> list[dict]:
    """Fetch a bounded OpenAlex Works search as raw records.

    Args:
        search_term: Search phrase sent to the OpenAlex Works API.
        limit: Maximum number of matching works to return.
        per_page: Number of works requested per API page.

    Returns:
        Raw OpenAlex work records with abstracts, in API result order.

    Raises:
        ValueError: If the search term or pagination limits are invalid.
    """
    if not search_term.strip():
        raise ValueError("search_term must not be blank")
    if limit < 1:
        raise ValueError("limit must be positive")
    if not 1 <= per_page <= MAX_PER_PAGE:
        raise ValueError(f"per_page must be between 1 and {MAX_PER_PAGE}")

    query = Works().search(search_term).filter(has_abstract=True)
    pages = query.paginate(
        method="page",
        per_page=per_page,
        n_max=limit,
    )
    return [dict(paper) for page in pages for paper in page][:limit]


def download_snapshot(
    search_term: str,
    output_path: Path,
    limit: int = DEFAULT_LIMIT,
    per_page: int = DEFAULT_PER_PAGE,
) -> int:
    """Download and persist OpenAlex result pages with safe resume support.

    Completed pages are written to a sibling ``.partial`` JSONL file. If a
    request fails, a later run with the same search settings continues from
    the next page. The final output path is replaced only after the download
    reaches its requested limit or OpenAlex has no more results.

    Args:
        search_term: Search phrase sent to the OpenAlex Works API.
        output_path: Destination path for the completed JSONL snapshot.
        limit: Maximum number of matching works to download.
        per_page: Number of works requested per API page.

    Returns:
        Number of works in the completed snapshot.

    Raises:
        ValueError: If the search term or pagination limits are invalid.
        ValueError: If an existing partial download uses different settings or
            contains malformed JSONL.
    """
    if not search_term.strip():
        raise ValueError("search_term must not be blank")
    if limit < 1:
        raise ValueError("limit must be positive")
    if not 1 <= per_page <= MAX_PER_PAGE:
        raise ValueError(f"per_page must be between 1 and {MAX_PER_PAGE}")

    partial_path = output_path.with_name(output_path.name + ".partial")
    metadata_path = output_path.with_name(output_path.name + ".partial.json")
    requested_metadata = {
        "search": search_term,
        "limit": limit,
        "per_page": per_page,
        "has_abstract": True,
        "last_completed_page": 0,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen_work_ids: set[str] = set()
    if partial_path.exists():
        if not metadata_path.exists():
            raise ValueError(
                f"Found {partial_path} without resume metadata at "
                f"{metadata_path}; rename or remove the partial file before "
                "starting a new download."
            )
        stored_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(
            stored_metadata.get(key) != value
            for key, value in requested_metadata.items()
            if key != "last_completed_page"
        ):
            raise ValueError(
                f"Partial download settings in {metadata_path} do not match "
                "this request. Use the original settings or move the partial "
                "files aside."
            )
        completed_count = 0
        unique_records = []
        with partial_path.open(encoding="utf-8") as partial_file:
            for line_number, line in enumerate(partial_file, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {partial_path} on line {line_number}."
                    ) from exc
                work_id = record.get("id") if isinstance(record, dict) else None
                if not isinstance(work_id, str) or not work_id:
                    raise ValueError(
                        f"Invalid OpenAlex work ID in {partial_path} "
                        f"on line {line_number}."
                    )
                canonical_work_id = work_id.rstrip("/").rsplit("/", 1)[-1]
                if canonical_work_id not in seen_work_ids:
                    unique_records.append(record)
                    seen_work_ids.add(canonical_work_id)
        completed_count = len(unique_records)
        if partial_path.stat().st_size:
            normalized_partial_path = partial_path.with_name(
                partial_path.name + ".tmp"
            )
            normalized_partial_path.write_text(
                "".join(
                    json.dumps(record, ensure_ascii=False) + "\n"
                    for record in unique_records
                ),
                encoding="utf-8",
            )
            normalized_partial_path.replace(partial_path)
        stored_metadata.setdefault(
            "last_completed_page", completed_count // per_page
        )
    else:
        completed_count = 0
        stored_metadata = requested_metadata.copy()
        _write_download_metadata(metadata_path, stored_metadata)

    if completed_count > limit:
        raise ValueError(
            f"Partial download contains {completed_count} works, above "
            f"requested limit {limit}; move it aside and restart."
        )
    if completed_count == limit:
        partial_path.replace(output_path)
        metadata_path.unlink(missing_ok=True)
        print(
            f"Completed existing partial download with {completed_count} works."
        )
        return completed_count

    start_page = int(stored_metadata["last_completed_page"]) + 1
    remaining_pages = MAX_PAGE_RESULTS - (start_page - 1) * per_page
    print(
        f"Downloading up to {limit} works with abstracts "
        f"(resuming at {completed_count}; {per_page} per page).",
        flush=True,
    )
    if remaining_pages > 0 and completed_count < limit:
        query = Works().search(search_term).filter(has_abstract=True)
        pages = query.paginate(
            method="page",
            page=start_page,
            per_page=per_page,
            n_max=remaining_pages,
        )
        with partial_path.open("a", encoding="utf-8") as partial_file:
            for page_number, page in enumerate(pages, start=start_page):
                page_records = [dict(paper) for paper in page]
                for record in page_records:
                    work_id = record.get("id")
                    if not isinstance(work_id, str) or not work_id:
                        raise ValueError(
                            f"OpenAlex returned a work without an ID on page "
                            f"{page_number}."
                        )
                    canonical_work_id = work_id.rstrip("/").rsplit("/", 1)[-1]
                    if canonical_work_id in seen_work_ids:
                        continue
                    partial_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    seen_work_ids.add(canonical_work_id)
                    completed_count += 1
                partial_file.flush()
                stored_metadata["last_completed_page"] = page_number
                _write_download_metadata(metadata_path, stored_metadata)
                print(
                    f"Downloaded {completed_count}/{limit} works "
                    f"with abstracts (page {page_number}).",
                    flush=True,
                )
                if completed_count < limit and len(page_records) == per_page:
                    time.sleep(PAGE_DELAY_S)
                if completed_count >= limit:
                    break

    partial_path.replace(output_path)
    metadata_path.unlink(missing_ok=True)
    print(f"Saved {completed_count} works to {output_path}")
    return completed_count


def _write_download_metadata(path: Path, metadata: dict[str, object]) -> None:
    """Atomically persist download settings and the last complete page.

    Args:
        path: Sidecar JSON path.
        metadata: Download parameters and progress checkpoint.
    """
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _configure_openalex() -> None:
    """Configure API credentials and retry behavior for OpenAlex requests."""
    config.api_key = os.getenv("OPENALEX_API_KEY")
    config.email = os.getenv("OPENALEX_MAILTO")
    config.max_retries = OPENALEX_MAX_RETRIES
    config.retry_backoff_factor = OPENALEX_RETRY_BACKOFF_S


def main() -> None:
    """Download a bounded OpenAlex search to a JSONL snapshot."""
    parser = argparse.ArgumentParser(
        description="Download a bounded OpenAlex Works search as JSONL."
    )
    parser.add_argument(
        "--search",
        default="retrieval-augmented generation",
        help=(
            "OpenAlex Works search phrase "
            "(default: retrieval-augmented generation)"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum number of works (default: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=DEFAULT_PER_PAGE,
        help=(
            f"Results per API page, from 1 to {MAX_PER_PAGE} "
            f"(default: {DEFAULT_PER_PAGE})"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/openalex_rag_works.jsonl"),
        help="Destination JSONL file",
    )
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")
    if not 1 <= args.per_page <= MAX_PER_PAGE:
        parser.error(f"--per-page must be between 1 and {MAX_PER_PAGE}")

    _configure_openalex()

    try:
        download_snapshot(
            args.search,
            args.output,
            limit=args.limit,
            per_page=args.per_page,
        )
    except Exception as exc:
        partial_path = args.output.with_name(args.output.name + ".partial")
        parser.exit(
            1,
            f"OpenAlex download failed: {exc}\n"
            f"Completed pages are preserved at {partial_path}; rerun the same "
            "command to resume.\n",
        )


if __name__ == "__main__":
    main()
