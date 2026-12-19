"""Gemini adapter using the maintained Google GenAI client SDK."""
from __future__ import annotations

from typing import Any, Iterator

from config import GEMINI_MODEL
from llm.base import BaseLLM, LLMResponse
from utils.logging_utils import setup_logging

logger = setup_logging("generation.log")
GeminiResponse = LLMResponse


class GeminiClient(BaseLLM):
    """Provider-neutral adapter; the SDK and credentials are loaded lazily."""

    def __init__(self, model_name: str = GEMINI_MODEL) -> None:
        super().__init__(model_name=model_name, api_key_env="GEMINI_API_KEY")
        self._client: Any = None

    def provider_name(self) -> str:
        return "gemini"

    def _generate_text(self, prompt: str) -> str:
        response = self._get_client().models.generate_content(model=self.model_name, contents=prompt)
        return response.text or ""

    def _stream_text(self, prompt: str) -> Iterator[str]:
        responses = self._get_client().models.generate_content_stream(model=self.model_name, contents=prompt)
        for response in responses:
            if response.text:
                yield response.text

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types
            logger.info("Initializing Gemini client for model %s", self.model_name)
            self._client = genai.Client(api_key=self._api_key(), http_options=types.HttpOptions(timeout=30000))
        return self._client
