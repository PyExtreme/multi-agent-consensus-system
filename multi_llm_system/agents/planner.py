"""Planner Agent — classifies task and generates an execution plan."""

from __future__ import annotations

import json
from typing import Any

from multi_llm_system.models.base import BaseLLMClient
from multi_llm_system.utils import ModelID, TaskType, logger

PLANNER_SYSTEM_PROMPT = """\
You are the Planner Agent in a multi-LLM orchestration system.

Your job is to analyze a user prompt and produce a structured execution plan.

## Instructions

1. Classify the task into exactly ONE of these types:
   - reasoning: logical analysis, math, problem-solving
   - extraction: pulling structured data from text
   - coding: writing, debugging, or reviewing code
   - research: investigating topics, comparing options, literature review
   - creative: writing, brainstorming, storytelling
   - general: anything that doesn't fit the above

2. Decide which models should handle this task (choose 2-4):
   - gpt-5.4: Strong general-purpose, good at coding and instruction following
   - claude-opus-4-6: Excellent at reasoning, nuance, and long-form analysis
   - claude-sonnet-4-6: Fast, good balance of quality and speed
   - gemini-2.5-pro: Strong at research, multimodal, broad knowledge

3. Determine the number of refinement iterations (1-3):
   - 1: Simple, well-defined tasks
   - 2: Moderate complexity, benefits from refinement
   - 3: Complex, multi-faceted tasks needing deep iteration

4. Define evaluation criteria weights (must sum to 1.0):
   - accuracy: factual correctness
   - completeness: coverage of all aspects
   - depth: analytical rigor
   - usefulness: practical value to the user

## Output Format

Return ONLY valid JSON (no markdown fences, no explanation):

{
  "task_type": "<type>",
  "models": ["model-id-1", "model-id-2"],
  "iterations": <int>,
  "evaluation_weights": {
    "accuracy": <float>,
    "completeness": <float>,
    "depth": <float>,
    "usefulness": <float>
  },
  "reasoning": "<one sentence explaining your classification>"
}
"""


class Planner:
    """Uses an LLM to classify the task and generate an execution plan."""

    def __init__(self, client: BaseLLMClient) -> None:
        self._client = client

    async def plan(
        self,
        prompt: str,
        available_models: list[ModelID],
        max_iterations: int = 3,
    ) -> dict[str, Any]:
        """Analyze the prompt and return an execution plan."""
        user_msg = (
            f"Analyze this user prompt and produce an execution plan.\n\n"
            f"Available models: {[m.value for m in available_models]}\n"
            f"Maximum allowed iterations: {max_iterations}\n\n"
            f"User prompt:\n{prompt}"
        )

        resp = await self._client.generate(user_msg, system_prompt=PLANNER_SYSTEM_PROMPT)

        if resp.error:
            logger.warning("Planner LLM call failed: %s — using fallback plan", resp.error)
            return self._fallback_plan(available_models, max_iterations)

        try:
            text = resp.response_text.strip()
            # Strip markdown code fences if present
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
            text = text.strip()

            plan = json.loads(text)
            plan = self._validate_plan(plan, available_models, max_iterations)
            logger.info("Planner produced plan: task_type=%s, models=%s, iterations=%d",
                        plan["task_type"], plan["models"], plan["iterations"])
            return plan
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("Planner output parse failed (%s) — using fallback", exc)
            return self._fallback_plan(available_models, max_iterations)

    def _validate_plan(
        self, plan: dict, available_models: list[ModelID], max_iterations: int
    ) -> dict[str, Any]:
        """Validate and sanitize the plan."""
        # Task type
        try:
            plan["task_type"] = TaskType(plan["task_type"]).value
        except (ValueError, KeyError):
            plan["task_type"] = TaskType.GENERAL.value

        # Models — keep only available ones
        available_ids = {m.value for m in available_models}
        requested = [m for m in plan.get("models", []) if m in available_ids]
        if len(requested) < 2:
            requested = [m.value for m in available_models]
        plan["models"] = requested

        # Iterations
        plan["iterations"] = min(
            max(int(plan.get("iterations", 2)), 1), max_iterations
        )

        # Evaluation weights — normalize
        weights = plan.get("evaluation_weights", {})
        for key in ("accuracy", "completeness", "depth", "usefulness"):
            weights.setdefault(key, 0.25)
        total = sum(weights[k] for k in ("accuracy", "completeness", "depth", "usefulness"))
        if total > 0:
            for k in ("accuracy", "completeness", "depth", "usefulness"):
                weights[k] = round(weights[k] / total, 3)
        plan["evaluation_weights"] = weights

        return plan

    @staticmethod
    def _fallback_plan(
        available_models: list[ModelID], max_iterations: int
    ) -> dict[str, Any]:
        """Sensible default plan when the planner LLM fails."""
        return {
            "task_type": TaskType.GENERAL.value,
            "models": [m.value for m in available_models],
            "iterations": min(2, max_iterations),
            "evaluation_weights": {
                "accuracy": 0.30,
                "completeness": 0.25,
                "depth": 0.20,
                "usefulness": 0.25,
            },
            "reasoning": "Fallback plan — planner was unavailable.",
        }
