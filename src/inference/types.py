from typing import Any, Protocol


class GenerationProvider(Protocol):
    def generate(self, prompt: str, response_schema: dict[str, Any]) -> str:
        """Generate a response that conforms to the supplied JSON schema.

        Args:
            prompt: Prompt sent to the generation provider.
            response_schema: JSON schema required for the response.

        Returns:
            Provider output serialized as JSON.
        """
