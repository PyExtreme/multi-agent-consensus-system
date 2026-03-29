"""Configuration management for the Multi-LLM Orchestration System."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskType(str, Enum):
    REASONING = "reasoning"
    EXTRACTION = "extraction"
    CODING = "coding"
    RESEARCH = "research"
    CREATIVE = "creative"
    GENERAL = "general"


class ModelID(str, Enum):
    GPT = "openai/gpt-5.4"
    CLAUDE_OPUS = "internal-bedrock/opus-46-v1"
    CLAUDE_SONNET = "internal-bedrock/sonnet-46"
    GEMINI_PRO = "analytics-genai/gemini-3-pro-preview"


@dataclass(frozen=True)
class ModelConfig:
    model_id: ModelID
    display_name: str
    temperature: float = 0.7
    max_tokens: int = 16384
    timeout_seconds: float = 120.0
    max_retries: int = 2
    weight: float = 1.0


# Default model configurations
DEFAULT_MODEL_CONFIGS: dict[ModelID, ModelConfig] = {
    ModelID.GPT: ModelConfig(
        model_id=ModelID.GPT,
        display_name="GPT-5.4",
        temperature=0.7,
        max_tokens=16384,
        timeout_seconds=180.0,
        weight=1.0,
    ),
    ModelID.CLAUDE_OPUS: ModelConfig(
        model_id=ModelID.CLAUDE_OPUS,
        display_name="Claude Opus 4.6",
        temperature=0.7,
        max_tokens=16384,
        timeout_seconds=180.0,
        weight=1.0,
    ),
    ModelID.CLAUDE_SONNET: ModelConfig(
        model_id=ModelID.CLAUDE_SONNET,
        display_name="Claude Sonnet 4.6",
        temperature=0.7,
        max_tokens=16384,
        timeout_seconds=180.0,
        weight=0.85,
    ),
    ModelID.GEMINI_PRO: ModelConfig(
        model_id=ModelID.GEMINI_PRO,
        display_name="Gemini Pro",
        temperature=0.7,
        max_tokens=16384,
        timeout_seconds=180.0,
        weight=0.95,
    ),
}

# Task-specific weight overrides
TASK_MODEL_WEIGHTS: dict[TaskType, dict[ModelID, float]] = {
    TaskType.CODING: {
        ModelID.GPT: 1.0,
        ModelID.CLAUDE_OPUS: 1.2,
        ModelID.CLAUDE_SONNET: 1.0,
        ModelID.GEMINI_PRO: 0.9,
    },
    TaskType.REASONING: {
        ModelID.GPT: 1.0,
        ModelID.CLAUDE_OPUS: 1.15,
        ModelID.CLAUDE_SONNET: 0.9,
        ModelID.GEMINI_PRO: 1.05,
    },
    TaskType.RESEARCH: {
        ModelID.GPT: 1.0,
        ModelID.CLAUDE_OPUS: 1.1,
        ModelID.CLAUDE_SONNET: 0.85,
        ModelID.GEMINI_PRO: 1.1,
    },
    TaskType.EXTRACTION: {
        ModelID.GPT: 1.0,
        ModelID.CLAUDE_OPUS: 1.0,
        ModelID.CLAUDE_SONNET: 1.0,
        ModelID.GEMINI_PRO: 1.0,
    },
    TaskType.CREATIVE: {
        ModelID.GPT: 1.05,
        ModelID.CLAUDE_OPUS: 1.15,
        ModelID.CLAUDE_SONNET: 0.9,
        ModelID.GEMINI_PRO: 1.0,
    },
    TaskType.GENERAL: {
        ModelID.GPT: 1.0,
        ModelID.CLAUDE_OPUS: 1.0,
        ModelID.CLAUDE_SONNET: 0.9,
        ModelID.GEMINI_PRO: 1.0,
    },
}

# Task-specific temperature overrides
TASK_TEMPERATURES: dict[TaskType, float] = {
    TaskType.CODING: 0.3,
    TaskType.EXTRACTION: 0.2,
    TaskType.REASONING: 0.5,
    TaskType.RESEARCH: 0.6,
    TaskType.CREATIVE: 0.9,
    TaskType.GENERAL: 0.7,
}


@dataclass
class SystemConfig:
    """Top-level system configuration, loaded from environment."""

    truefoundry_api_key: str = ""
    truefoundry_base_url: str = "https://truefoundry.innovaccer.com/api/llm/chat/completions"
    default_max_iterations: int = 3
    default_models: list[ModelID] = field(
        default_factory=lambda: list(ModelID)
    )
    evaluator_model: ModelID = ModelID.CLAUDE_OPUS
    planner_model: ModelID = ModelID.CLAUDE_SONNET
    synthesizer_model: ModelID = ModelID.CLAUDE_OPUS
    log_dir: str = "logs"
    db_path: str = "consensus.db"
    host: str = "0.0.0.0"
    port: int = 8000

    @classmethod
    def from_env(cls) -> SystemConfig:
        return cls(
            truefoundry_api_key=os.environ.get("TRUEFOUNDRY_API_KEY", ""),
            truefoundry_base_url=os.environ.get(
                "TRUEFOUNDRY_BASE_URL",
                "https://truefoundry.innovaccer.com/api/llm/chat/completions",
            ),
            default_max_iterations=int(
                os.environ.get("MAX_ITERATIONS", "3")
            ),
            log_dir=os.environ.get("LOG_DIR", "logs"),
            db_path=os.environ.get("DB_PATH", "consensus.db"),
            host=os.environ.get("HOST", "0.0.0.0"),
            port=int(os.environ.get("PORT", "8000")),
        )

    def get_available_models(self) -> list[ModelID]:
        """Return all models if API key is configured."""
        if self.truefoundry_api_key:
            return list(self.default_models)
        return []

    def get_model_config(
        self, model_id: ModelID, task_type: TaskType | None = None
    ) -> ModelConfig:
        """Get model config with optional task-specific overrides."""
        base = DEFAULT_MODEL_CONFIGS[model_id]
        if task_type is None:
            return base

        weight = TASK_MODEL_WEIGHTS.get(task_type, {}).get(
            model_id, base.weight
        )
        temperature = TASK_TEMPERATURES.get(task_type, base.temperature)

        return ModelConfig(
            model_id=base.model_id,
            display_name=base.display_name,
            temperature=temperature,
            max_tokens=base.max_tokens,
            timeout_seconds=base.timeout_seconds,
            max_retries=base.max_retries,
            weight=weight,
        )
