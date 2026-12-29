"""Tests for grounded answer generation and citation validation."""

from __future__ import annotations

import unittest
from typing import Any

from src.api.schemas import RetrievedChunk
from src.inference.service import AnswerGenerationError, AnswerGenerator


class StaticProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.prompt = ""
        self.response_schema: dict[str, Any] = {}

    def generate(self, prompt: str, response_schema: dict[str, Any]) -> str:
        self.prompt = prompt
        self.response_schema = response_schema
        return self.content


class TestAnswerGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.chunk = RetrievedChunk(
            chunk_id="runbook#c001",
            doc_id="runbook",
            content="Promote the elected standby with pg_ctl promote.",
            metadata={
                "title": "Database Failover",
                "authors": [{"name": "Ada"}],
                "publication_year": 2025,
                "abstract": "A study of safe database failover.",
            },
        )

    def test_returns_valid_answer_citing_retrieved_context(self) -> None:
        provider = StaticProvider(
            '{"answer":"Use pg_ctl promote.",'
            '"citations":[{"chunk_id":"runbook#c001"}],'
            '"abstained":false}'
        )

        answer = AnswerGenerator(provider).generate(
            "How do I promote the standby?", [self.chunk]
        )

        self.assertEqual(answer.answer, "Use pg_ctl promote.")
        self.assertEqual(answer.citations[0].chunk_id, self.chunk.chunk_id)
        self.assertIn("How do I promote the standby?", provider.prompt)
        self.assertIn(self.chunk.content, provider.prompt)
        self.assertIn("runbook#c001", provider.prompt)
        self.assertIn("TITLE: Database Failover", provider.prompt)
        self.assertIn("AUTHORS: Ada", provider.prompt)
        self.assertIn("PUBLICATION_YEAR: 2025", provider.prompt)
        self.assertIn(
            "ABSTRACT: A study of safe database failover.", provider.prompt
        )
        self.assertIn("WORK_ID is not a citation ID", provider.prompt)
        self.assertIn("Retrieved chunks are ordered", provider.prompt)
        self.assertIn("with its exact TITLE", provider.prompt)
        self.assertIn(
            "brief summary of its topic and findings", provider.prompt
        )
        self.assertIn(
            "do not return only the title when an abstract or passage is "
            "available",
            provider.prompt,
        )
        self.assertIn("properties", provider.response_schema)
        self.assertEqual(
            provider.response_schema["$defs"]["Citation"]["properties"][
                "chunk_id"
            ]["enum"],
            ["runbook#c001"],
        )

    def test_rejects_citation_not_in_retrieved_context(self) -> None:
        provider = StaticProvider(
            '{"answer":"Promote it.","citations":[{"chunk_id":"other#c000"}],'
            '"abstained":false}'
        )

        with self.assertRaisesRegex(AnswerGenerationError, "not retrieved"):
            AnswerGenerator(provider).generate("How?", [self.chunk])

    def test_converts_answer_without_citation_or_abstention_to_abstention(
        self,
    ) -> None:
        provider = StaticProvider(
            '{"answer":"Promote it.","citations":[],"abstained":false}'
        )

        answer = AnswerGenerator(provider).generate("How?", [self.chunk])

        self.assertTrue(answer.abstained)
        self.assertEqual(answer.citations, [])
        self.assertIn("could not find", answer.answer.lower())

    def test_rejects_duplicate_citations(self) -> None:
        provider = StaticProvider(
            '{"answer":"Promote it.","citations":['
            '{"chunk_id":"runbook#c001"},{"chunk_id":"runbook#c001"}],'
            '"abstained":false}'
        )

        with self.assertRaisesRegex(AnswerGenerationError, "duplicate"):
            AnswerGenerator(provider).generate("How?", [self.chunk])

    def test_accepts_abstention_without_context(self) -> None:
        provider = StaticProvider(
            '{"answer":"I do not have enough context.",'
            '"citations":[],"abstained":true}'
        )

        answer = AnswerGenerator(provider).generate("How?", [])

        self.assertTrue(answer.abstained)
        self.assertEqual(answer.citations, [])

    def test_rejects_invalid_provider_json(self) -> None:
        with self.assertRaisesRegex(AnswerGenerationError, "invalid response"):
            AnswerGenerator(StaticProvider("not json")).generate(
                "How?", [self.chunk]
            )


if __name__ == "__main__":
    unittest.main()
