"""Abstract base class for all LLM clients."""

from __future__ import annotations

import abc

from multi_llm_system.utils import ModelConfig, ModelResponse


class BaseLLMClient(abc.ABC):
    """Every model client implements this interface."""

    def __init__(self, api_key: str, config: ModelConfig) -> None:
        self.api_key = api_key
        self.config = config

    @abc.abstractmethod
    async def generate(self, prompt: str, system_prompt: str = "") -> ModelResponse:
        """Send a prompt and return a structured ModelResponse."""

    async def close(self) -> None:
        """Override to close underlying HTTP clients."""
