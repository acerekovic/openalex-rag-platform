"""Tests for OpenAlex record preparation and document chunking."""

from __future__ import annotations

import unittest
from importlib import resources
from pathlib import Path

try:
    from src.processing.documents import (
        MarkdownChunker,
        chunks_for_work,
        prepare_work,
        reconstruct_abstract,
    )
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.processing.documents import (
        MarkdownChunker,
        chunks_for_work,
        prepare_work,
        reconstruct_abstract,
    )


class TestMarkdownChunker(unittest.TestCase):
    def setUp(self) -> None:
        self.chunker = MarkdownChunker(max_chunk_chars=600)
        # Load a representative Markdown fixture from the processing package.
        resource_path = (
            resources.files("src.processing") / "testdata" / "W1000000001.md"
        )
        self.sample_file = Path(str(resource_path))

    def test_chunk_real_file_on_disk(self) -> None:
        """Tests that chunk_file reads a fixture and returns valid chunks."""
        chunks = self.chunker.chunk_file(self.sample_file)

        self.assertGreater(
            len(chunks), 0, "Should have created chunks from the sample file."
        )

        # Verify doc_id is derived from the file stem
        for chunk in chunks:
            self.assertEqual(chunk.doc_id, "W1000000001")
            self.assertTrue(chunk.chunk_id.startswith("W1000000001#c"))

    def test_heading_hierarchy_from_file(self) -> None:
        """Verifies section_path breadcrumbs from the real document headings."""
        chunks = self.chunker.chunk_file(self.sample_file)

        methods_chunks = [c for c in chunks if "Methods" in c.section_path]
        self.assertGreater(len(methods_chunks), 0)
        self.assertEqual(
            methods_chunks[0].section_path,
            ["Graph Retrieval for Scientific Literature", "Methods"],
        )

        results_chunks = [c for c in chunks if "Results" in c.section_path]
        self.assertGreater(len(results_chunks), 0)
        self.assertEqual(
            results_chunks[0].section_path,
            ["Graph Retrieval for Scientific Literature", "Results"],
        )

    def test_code_fences_preserved_from_file(self) -> None:
        """Verifies Markdown code blocks are preserved in chunks."""
        chunks = self.chunker.chunk_file(self.sample_file)

        code_chunks = [
            chunk for chunk in chunks if "related_works =" in chunk.content
        ]
        self.assertEqual(len(code_chunks), 1)
        self.assertTrue(code_chunks[0].metadata["has_code"])
        self.assertIn("```python", code_chunks[0].content)

    def test_chunk_text_matches_explicit_expected_chunks(self) -> None:
        """Checks the supplied document ID and expected chunk content."""
        doc_id = "W1000000003"
        content = "# Research Work\n\nIntro text.\n\n## Findings\n\nKey result."

        chunks = self.chunker.chunk_text(content=content, doc_id=doc_id)

        actual = [
            (
                chunk.chunk_id,
                chunk.doc_id,
                chunk.content,
                chunk.section_path,
                chunk.metadata,
            )
            for chunk in chunks
        ]
        expected = [
            (
                "W1000000003#c000",
                "W1000000003",
                "Intro text.",
                ["Research Work"],
                {"char_count": 11, "has_code": False},
            ),
            (
                "W1000000003#c001",
                "W1000000003",
                "Key result.",
                ["Research Work", "Findings"],
                {"char_count": 11, "has_code": False},
            ),
        ]
        self.assertEqual(actual, expected)

    def test_openalex_work_is_prepared_and_chunked_as_plain_text(self) -> None:
        work = prepare_work(
            {
                "id": "https://openalex.org/W123",
                "title": "Graph retrieval",
                "abstract_inverted_index": {"A": [0], "study": [1]},
                "authorships": [],
                "topics": [],
                "referenced_works": ["https://openalex.org/W456"],
            }
        )

        chunks = chunks_for_work(work)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].doc_id, "W123")
        self.assertEqual(chunks[0].chunk_id, "W123#c000")
        self.assertIn("A study", chunks[0].content)
        self.assertTrue(chunks[0].content.startswith("Title: Graph retrieval"))
        self.assertNotIn("#", chunks[0].content)
        self.assertEqual(
            chunks[0].metadata["openalex_id"], "https://openalex.org/W123"
        )
        self.assertEqual(chunks[0].metadata["abstract"], "A study")
        self.assertEqual(
            chunks[0].metadata["referenced_works"],
            ["https://openalex.org/W456"],
        )

    def test_chunks_for_work_splits_long_plain_text(self) -> None:
        work = prepare_work(
            {
                "id": "https://openalex.org/W123",
                "title": "Graph retrieval",
                "abstract_inverted_index": {
                    "retrieval": list(range(80)),
                    "graph": list(range(80, 160)),
                },
            }
        )

        chunks = chunks_for_work(work, max_chunk_chars=80)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.content) <= 80 for chunk in chunks))
        self.assertEqual(
            [chunk.chunk_id for chunk in chunks],
            [f"W123#c{index:03d}" for index in range(len(chunks))],
        )

    def test_reconstruct_abstract_restores_token_order(self) -> None:
        self.assertEqual(
            reconstruct_abstract(
                {"Graph": [3], "retrieval": [0], "for": [1], "papers": [2]}
            ),
            "retrieval for papers Graph",
        )

    def test_prepare_work_selects_authors_topics_and_references(self) -> None:
        work = prepare_work(
            {
                "id": "https://openalex.org/W123",
                "title": "A study",
                "publication_year": 2024,
                "abstract_inverted_index": {"A": [0], "study": [1]},
                "authorships": [
                    {
                        "author": {
                            "id": "https://openalex.org/A1",
                            "display_name": "Ada",
                        }
                    }
                ],
                "topics": [
                    {
                        "id": "https://openalex.org/T1",
                        "display_name": "Retrieval",
                    }
                ],
                "referenced_works": ["https://openalex.org/W456"],
                "primary_location": {
                    "source": {"display_name": "Journal of Examples"}
                },
            }
        )

        self.assertEqual(work["id"], "W123")
        self.assertEqual(work["openalex_id"], "https://openalex.org/W123")
        self.assertEqual(work["abstract"], "A study")
        self.assertEqual(work["authors"][0]["name"], "Ada")
        self.assertEqual(work["topics"][0]["name"], "Retrieval")
        self.assertEqual(
            work["referenced_works"], ["https://openalex.org/W456"]
        )
        self.assertEqual(work["source"], "Journal of Examples")

    def test_chunk_file_uses_supplied_doc_id(self) -> None:
        """Checks an explicit doc_id overrides the file-name-derived ID."""
        chunks = self.chunker.chunk_file(self.sample_file, doc_id="incident-42")

        self.assertEqual(
            [(chunk.chunk_id, chunk.doc_id) for chunk in chunks],
            [
                ("incident-42#c000", "incident-42"),
                ("incident-42#c001", "incident-42"),
                ("incident-42#c002", "incident-42"),
            ],
        )

    def test_chunk_ids_are_stable_across_repeated_chunking(self) -> None:
        first = self.chunker.chunk_file(self.sample_file)
        second = self.chunker.chunk_file(self.sample_file)

        self.assertEqual(
            [(chunk.chunk_id, chunk.content) for chunk in first],
            [(chunk.chunk_id, chunk.content) for chunk in second],
        )

    def test_missing_file_raises_error(self) -> None:
        """Verifies chunking a missing file raises FileNotFoundError."""
        non_existent_file = Path(
            str(
                resources.files("src.processing")
                / "testdata"
                / "does_not_exist.md"
            )
        )
        with self.assertRaises(FileNotFoundError):
            self.chunker.chunk_file(non_existent_file)


if __name__ == "__main__":
    unittest.main()
