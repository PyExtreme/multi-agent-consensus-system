"""Synthesizer Agent — produces the final combined answer."""

from __future__ import annotations

import json
from typing import Any

from multi_llm_system.models.base import BaseLLMClient
from multi_llm_system.utils import IterationRecord, ModelResponse, logger

SYNTHESIZER_SYSTEM_PROMPT = """\
You are the Final Synthesizer in a multi-LLM orchestration system.

You will receive:
- The original user prompt
- Multiple model responses from the best iteration
- Evaluation data (scores, strengths, weaknesses, missing insights)
- A history of all iterations showing how responses improved

## Your Job

Produce the BEST POSSIBLE final answer by:

1. **Combining** the strongest parts of each model's response
2. **Resolving** any contradictions between models (prefer the response with
   higher accuracy score; if close, include both viewpoints with caveats)
3. **Filling gaps** using insights that were flagged as missing
4. **Removing** any hallucinations that were identified
5. **Structuring** the answer clearly with headings, bullets, or numbered
   steps as appropriate for the content

## Output Rules

- Do NOT mention that you are synthesizing from multiple models
- Do NOT reference model names (GPT, Claude, Gemini) in the output
- Write as if you are a single expert providing a comprehensive answer
- Match the tone and format the user would expect (technical for code,
  narrative for research, structured for extraction, etc.)
- If the original prompt specifies an output format (JSON schema, sections,
  fields), you MUST follow that exact format and include ALL requested
  sections. Do not skip any section — if the user asked for medications,
  dosages, lifestyle, follow-up, etc., every single one must be present.
- COMPLETE THE ENTIRE RESPONSE. Do not stop early. Every section requested
  in the original prompt must appear in your output.
- Be thorough but concise — substance over filler
"""


class Synthesizer:
    """Combines the best parts of all model responses into a final answer."""

    def __init__(self, client: BaseLLMClient) -> None:
        self._client = client

    async def synthesize(
        self,
        original_prompt: str,
        iterations: list[IterationRecord],
        final_evaluation: dict[str, Any],
    ) -> str:
        """Produce the final synthesized answer."""
        # Use the last iteration's responses
        last_iter = iterations[-1]
        responses = last_iter.responses

        # Build context from iteration history
        history_summary = self._build_history_summary(iterations)

        # Build the responses block
        responses_block = ""
        for r in responses:
            if r.error:
                continue
            # Find this model's evaluation
            model_eval = self._find_eval(r.model_id, final_evaluation)
            responses_block += (
                f"\n--- Model: {r.model_id} (score: {model_eval.get('weighted_total', 'N/A')}) ---\n"
                f"Strengths: {model_eval.get('strengths', [])}\n"
                f"Weaknesses: {model_eval.get('weaknesses', [])}\n"
                f"Response:\n{r.response_text}\n"
            )

        missing = final_evaluation.get("missing_insights", [])
        hallucinations = final_evaluation.get("hallucinations_found", [])

        user_msg = (
            f"## Original User Prompt\n{original_prompt}\n\n"
            f"## Iteration History\n{history_summary}\n\n"
            f"## Model Responses (Final Iteration) with Evaluations\n{responses_block}\n\n"
            f"## Missing Insights to Address\n{json.dumps(missing)}\n\n"
            f"## Identified Hallucinations to Avoid\n{json.dumps(hallucinations)}\n\n"
            f"## Overall Evaluator Feedback\n{final_evaluation.get('overall_feedback', '')}\n\n"
            f"Now produce the final, comprehensive answer."
        )

        resp = await self._client.generate(user_msg, system_prompt=SYNTHESIZER_SYSTEM_PROMPT)

        if resp.error:
            logger.warning("Synthesizer failed: %s — returning best single response", resp.error)
            return self._fallback_best_response(responses, final_evaluation)

        logger.info("Synthesizer produced final answer (%d chars)", len(resp.response_text))
        return resp.response_text

    def _build_history_summary(self, iterations: list[IterationRecord]) -> str:
        """Summarize how responses improved across iterations."""
        lines = []
        for it in iterations:
            successful = [r for r in it.responses if not r.error]
            avg_latency = (
                sum(r.latency_ms for r in successful) / len(successful)
                if successful
                else 0
            )
            lines.append(
                f"Iteration {it.iteration}: "
                f"{len(successful)}/{len(it.responses)} models responded, "
                f"avg latency {avg_latency:.0f}ms"
            )
            if it.refinement_notes:
                lines.append(f"  Refinement: {it.refinement_notes[:200]}")
        return "\n".join(lines)

    @staticmethod
    def _find_eval(model_id: str, evaluation: dict[str, Any]) -> dict:
        """Find a model's evaluation entry."""
        for ev in evaluation.get("evaluations", []):
            if ev.get("model_id") == model_id:
                return ev
        return {}

    @staticmethod
    def _fallback_best_response(
        responses: list[ModelResponse], evaluation: dict[str, Any]
    ) -> str:
        """Return the highest-scored single response as fallback."""
        best_id = evaluation.get("best_model")
        for r in responses:
            if r.model_id == best_id and not r.error:
                return r.response_text
        # If best model had an error, return first successful response
        for r in responses:
            if not r.error and r.response_text:
                return r.response_text
        return "All models failed to produce a response."
