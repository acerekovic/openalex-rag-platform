"""Tests for the Ollama chat provider."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import httpx

from src.inference.ollama import OllamaProvider
from src.inference.service import AnswerGenerationError


class TestOllamaProvider(unittest.TestCase):
    """Tests for schema-constrained Ollama API requests."""

    @patch("src.inference.ollama.httpx.Client")
    def test_posts_schema_constrained_request_to_ollama(
        self, mock_client_class: MagicMock
    ) -> None:
        """Verify request URL, payload, and generated content handling."""
        mock_client = mock_client_class.return_value.__enter__.return_value
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {
                "content": '{"answer":"ok","citations":[],"abstained":true}'
            }
        }
        mock_client.post.return_value = mock_response
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
        }

        result = OllamaProvider(
            "http://ollama:11434/", model="test-model", timeout_s=2.5
        ).generate("prompt", schema)

        self.assertEqual(
            result, '{"answer":"ok","citations":[],"abstained":true}'
        )
        mock_client_class.assert_called_once_with(timeout=2.5)
        mock_client.post.assert_called_once_with(
            "http://ollama:11434/api/chat",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "prompt"}],
                "format": schema,
                "stream": False,
            },
        )
        mock_response.raise_for_status.assert_called_once_with()

    def test_rejects_non_positive_timeout(self) -> None:
        """Reject a timeout that cannot represent a positive wait duration."""
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            OllamaProvider(
                "http://ollama:11434", model="test-model", timeout_s=0
            )

    @patch("src.inference.ollama.httpx.Client")
    def test_surfaces_connection_errors(
        self, mock_client_class: MagicMock
    ) -> None:
        """Include connection failure details in the reported provider error."""
        mock_client = mock_client_class.return_value.__enter__.return_value
        mock_client.post.side_effect = httpx.ConnectError("connection refused")

        with self.assertRaisesRegex(
            AnswerGenerationError, "Ollama request failed: connection refused"
        ):
            OllamaProvider("http://ollama:11434", model="test-model").generate(
                "prompt", {}
            )

    @patch("src.inference.ollama.httpx.Client")
    def test_reports_request_timeouts(
        self, mock_client_class: MagicMock
    ) -> None:
        """Reports timeout type and configured duration on timeout."""
        mock_client = mock_client_class.return_value.__enter__.return_value
        mock_client.post.side_effect = httpx.ReadTimeout("request timed out")

        with self.assertRaisesRegex(
            AnswerGenerationError,
            "timed out after 12 seconds \\(ReadTimeout\\)",
        ):
            OllamaProvider(
                "http://ollama:11434",
                model="test-model",
                timeout_s=12,
            ).generate("prompt", {})

    @patch("src.inference.ollama.httpx.Client")
    def test_reports_http_status_errors(
        self, mock_client_class: MagicMock
    ) -> None:
        """Report the HTTP response status returned by Ollama."""
        mock_client = mock_client_class.return_value.__enter__.return_value
        response = httpx.Response(
            503, request=httpx.Request("POST", "http://ollama")
        )
        mock_client.post.return_value.raise_for_status.side_effect = (
            httpx.HTTPStatusError(
                "service unavailable",
                request=response.request,
                response=response,
            )
        )

        with self.assertRaisesRegex(AnswerGenerationError, "HTTP 503"):
            OllamaProvider("http://ollama:11434", model="test-model").generate(
                "prompt", {}
            )

    @patch("src.inference.ollama.httpx.Client")
    def test_rejects_missing_message_content(
        self, mock_client_class: MagicMock
    ) -> None:
        """Reject responses without the generated message content field."""
        mock_client = mock_client_class.return_value.__enter__.return_value
        mock_client.post.return_value.json.return_value = {"message": {}}

        with self.assertRaisesRegex(AnswerGenerationError, "did not contain"):
            OllamaProvider("http://ollama:11434", model="test-model").generate(
                "prompt", {}
            )


if __name__ == "__main__":
    unittest.main()
