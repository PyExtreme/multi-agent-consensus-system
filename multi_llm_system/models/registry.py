"""Factory for creating LLM clients from config."""

from __future__ import annotations

from multi_llm_system.utils import ModelConfig, ModelID, SystemConfig

from .base import BaseLLMClient
from .truefoundry_client import TrueFoundryClient


def get_client(model_id: ModelID, system_config: SystemConfig, model_config: ModelConfig) -> BaseLLMClient:
    """Instantiate a TrueFoundry client for any model ID."""
    return TrueFoundryClient(
        api_key=system_config.truefoundry_api_key,
        base_url=system_config.truefoundry_base_url,
        config=model_config,
    )
