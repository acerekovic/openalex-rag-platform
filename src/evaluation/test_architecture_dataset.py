import json

import pytest

from src.evaluation.runner import load_dataset


def test_load_dataset_normalizes_openalex_urls(tmp_path) -> None:
    dataset = tmp_path / "eval.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "query": "graph retrieval",
                    "relevant_work_ids": ["https://openalex.org/W123"],
                    "expected_answer_terms": ["graph"],
                }
            ]
        ),
        encoding="utf-8",
    )

    examples, records = load_dataset(dataset)

    assert examples[0].relevant_chunk_ids == ["W123"]
    assert records[0]["expected_answer_terms"] == ["graph"]


def test_load_dataset_rejects_duplicate_ids_after_normalization(tmp_path) -> None:
    dataset = tmp_path / "eval.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "query": "graph retrieval",
                    "relevant_work_ids": ["W123", "https://openalex.org/W123"],
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate work IDs"):
        load_dataset(dataset)
