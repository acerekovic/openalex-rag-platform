"""Tests for the OpenAlex snapshot ingestion pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingestion.pipeline import build_parser, load_jsonl_works


def test_pipeline_requires_local_jsonl_snapshot() -> None:
    parser = build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([])
    assert exc_info.value.code == 2

    args = parser.parse_args(["--input-jsonl", "works.jsonl"])
    assert args.input_jsonl == Path("works.jsonl")
    assert not hasattr(args, "search")


def test_load_jsonl_works_reads_object_records_and_skips_blank_lines(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "works.jsonl"
    snapshot.write_text('{"id":"W1"}\n\n{"id":"W2"}\n', encoding="utf-8")

    assert load_jsonl_works(snapshot) == [{"id": "W1"}, {"id": "W2"}]


def test_load_jsonl_works_reports_invalid_json_line(tmp_path: Path) -> None:
    snapshot = tmp_path / "works.jsonl"
    snapshot.write_text('{"id":"W1"}\nnot-json\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        load_jsonl_works(snapshot)


def test_load_jsonl_works_requires_each_record_to_be_an_object(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "works.jsonl"
    snapshot.write_text(
        json.dumps(["not", "a", "work"]) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="JSON object on line 1"):
        load_jsonl_works(snapshot)
