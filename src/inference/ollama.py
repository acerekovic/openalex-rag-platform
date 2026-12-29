"""Ollama chat provider for schema-constrained answer generation."""

from __future__ import annotations

from typing import Any

import httpx

from src.inference.service import AnswerGenerationError


class OllamaProvider:
    """Ollama /api/chat adapter that requests schema-constrained JSON output.

    Args:
        base_url: Base URL of the Ollama server.
        model: Ollama model name to use for generation.
        timeout_s: Maximum time in seconds to wait for an HTTP operation.
    """

    def __init__(
        self, base_url: str, model: str, timeout_s: float = 30.0
    ) -> None:
        """Initialize the provider with a server, model, and request timeout.

        Args:
            base_url: Base URL of the Ollama server.
            model: Ollama model name to use for generation.
            timeout_s: Maximum time in seconds to wait for an HTTP operation.

        Raises:
            ValueError: If the timeout is not positive.
        """
        if timeout_s <= 0:
            raise ValueError("generation timeout must be greater than zero")
        self.endpoint = f"{base_url.rstrip('/')}/api/chat"
        self.model = model
        self.timeout_s = timeout_s

    def generate(self, prompt: str, response_schema: dict[str, Any]) -> str:
        """Generate schema-constrained JSON content using Ollama.

        Args:
            prompt: User prompt sent to the model.
            response_schema: JSON schema required for the model response.

        Returns:
            Generated message content as a string.

        Raises:
            AnswerGenerationError: If the request fails or returns invalid data.
        """
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.post(
                    self.endpoint,
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "format": response_schema,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise AnswerGenerationError(
                "Ollama returned HTTP "
                f"{exc.response.status_code} for /api/chat."
            ) from exc
        except httpx.TimeoutException as exc:
            raise AnswerGenerationError(
                f"Ollama request timed out after {self.timeout_s:g} seconds "
                f"({type(exc).__name__})."
            ) from exc
        except httpx.HTTPError as exc:
            detail = str(exc).strip() or type(exc).__name__
            raise AnswerGenerationError(
                f"Ollama request failed: {detail}"
            ) from exc
        except ValueError as exc:
            raise AnswerGenerationError(
                "Ollama returned invalid JSON."
            ) from exc

        try:
            content = payload["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise AnswerGenerationError(
                "Ollama response did not contain generated message content."
            ) from exc
        if not isinstance(content, str):
            raise AnswerGenerationError(
                "Ollama generated content was not text."
            )
        return content
