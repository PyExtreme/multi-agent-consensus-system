"""Refinement Engine — rewrites prompts based on evaluation feedback."""

from __future__ import annotations

import json
from typing import Any

from multi_llm_system.models.base import BaseLLMClient
from multi_llm_system.utils import logger

REFINEMENT_SYSTEM_PROMPT = """\
You are the Prompt Refinement Engine in a multi-LLM orchestration system.

You will receive:
- The current prompt that was sent to multiple LLMs
- Evaluation results showing scores, weaknesses, and missing insights
- The iteration number

## Your Job

Rewrite the prompt to get BETTER responses in the next iteration.

## Strategies

1. **Add specificity** where responses were vague or incomplete
2. **Constrain format** if responses were poorly structured
3. **Add explicit requirements** for insights that were missing
4. **Clarify ambiguity** if models interpreted the prompt differently
5. **Request evidence/reasoning** if responses lacked depth
6. **Counter hallucinations** by asking for verifiable claims only

## Rules

- Keep the core intent of the original prompt intact
- Do NOT change what the user is asking — only improve HOW you ask it
- The refined prompt should stand alone (don't reference "previous attempt")
- Be direct and specific — longer isn't always better

## Output Format

Return ONLY valid JSON (no markdown fences):

{
  "refined_prompt": "<the improved prompt>",
  "changes_made": ["<list of specific changes>"],
  "reasoning": "<why these changes should improve results>"
}
"""


class RefinementEngine:
    """Rewrites prompts based on evaluation feedback to improve next iteration."""

    def __init__(self, client: BaseLLMClient) -> None:
        self._client = client

    async def refine(
        self,
        current_prompt: str,
        evaluation: dict[str, Any],
        iteration: int,
    ) -> tuple[str, str]:
        """
        Refine the prompt based on evaluation feedback.

        Returns:
            (refined_prompt, refinement_notes)
        """
        weaknesses_all = []
        for ev in evaluation.get("evaluations", []):
            for w in ev.get("weaknesses", []):
                weaknesses_all.append(f"[{ev['model_id']}] {w}")

        user_msg = (
            f"## Current Prompt (Iteration {iteration})\n{current_prompt}\n\n"
            f"## Evaluation Results\n"
            f"Overall feedback: {evaluation.get('overall_feedback', 'N/A')}\n\n"
            f"Missing insights: {json.dumps(evaluation.get('missing_insights', []))}\n\n"
            f"Hallucinations found: {json.dumps(evaluation.get('hallucinations_found', []))}\n\n"
            f"Weaknesses across all models:\n"
            + "\n".join(f"- {w}" for w in weaknesses_all)
            + "\n\nNow produce the refined prompt."
        )

        resp = await self._client.generate(user_msg, system_prompt=REFINEMENT_SYSTEM_PROMPT)

        if resp.error:
            logger.warning("Refinement LLM failed: %s — appending heuristic additions", resp.error)
            return self._fallback_refine(current_prompt, evaluation)

        try:
            text = resp.response_text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
            text = text.strip()

            result = json.loads(text)
            refined = result.get("refined_prompt", current_prompt)
            changes = result.get("changes_made", [])
            reasoning = result.get("reasoning", "")

            notes = f"Changes: {'; '.join(changes)}. Reasoning: {reasoning}"
            logger.info("Prompt refined: %d changes made", len(changes))
            return refined, notes

        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Refinement parse failed (%s) — using heuristic", exc)
            return self._fallback_refine(current_prompt, evaluation)

    @staticmethod
    def _fallback_refine(
        current_prompt: str, evaluation: dict[str, Any]
    ) -> tuple[str, str]:
        """Heuristic prompt refinement when the LLM is unavailable."""
        additions = []

        missing = evaluation.get("missing_insights", [])
        if missing:
            additions.append(
                "Please also address the following aspects: "
                + "; ".join(missing[:5])
            )

        feedback = evaluation.get("overall_feedback", "")
        if feedback:
            additions.append(
                "Important: provide specific evidence and detailed reasoning "
                "for all claims. Be comprehensive and thorough."
            )

        if not additions:
            additions.append(
                "Please provide a more detailed, well-structured, and "
                "comprehensive response with specific examples."
            )

        refined = current_prompt + "\n\n" + "\n".join(additions)
        notes = "Heuristic refinement — appended specificity requirements"
        return refined, notes
