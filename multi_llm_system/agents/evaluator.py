"""Evaluator / Critic Agent — scores and compares model responses."""

from __future__ import annotations

import json
from typing import Any

from multi_llm_system.models.base import BaseLLMClient
from multi_llm_system.utils import EvaluationScore, ModelResponse, logger

EVALUATOR_SYSTEM_PROMPT = """\
You are the Evaluator Agent in a multi-LLM orchestration system.

You will receive:
- The original user prompt
- Multiple model responses (each labelled with model ID)
- Evaluation weight criteria

## Your Tasks

1. **Score** each response on four dimensions (0.0 to 10.0):
   - accuracy: factual correctness, absence of hallucinations
   - completeness: how fully the response addresses all aspects of the prompt
   - depth: analytical rigor, nuance, and insight
   - usefulness: practical value, clarity, actionability

2. **Identify** for each response:
   - strengths: what this response does well (list of short strings)
   - weaknesses: what is missing, wrong, or weak (list of short strings)

3. **Compute** a weighted_total for each response using the provided weights.

4. **Provide** overall_feedback: a short paragraph summarizing what the best
   response got right, what ALL responses missed, and specific suggestions
   for how to improve the prompt to get better answers in the next iteration.

## Output Format

Return ONLY valid JSON (no markdown fences):

{
  "evaluations": [
    {
      "model_id": "<model-id>",
      "accuracy": <float>,
      "completeness": <float>,
      "depth": <float>,
      "usefulness": <float>,
      "weighted_total": <float>,
      "strengths": ["..."],
      "weaknesses": ["..."]
    }
  ],
  "overall_feedback": "<string>",
  "best_model": "<model-id>",
  "missing_insights": ["<insight not covered by any model>"],
  "hallucinations_found": ["<specific hallucination if any>"]
}
"""


class Evaluator:
    """Uses an LLM to critically evaluate and compare model responses."""

    def __init__(self, client: BaseLLMClient) -> None:
        self._client = client

    async def evaluate(
        self,
        prompt: str,
        responses: list[ModelResponse],
        evaluation_weights: dict[str, float],
    ) -> dict[str, Any]:
        """Evaluate all model responses and return structured scores."""
        # Build the evaluation request
        responses_text = ""
        for r in responses:
            if r.error:
                responses_text += (
                    f"\n--- Model: {r.model_id} ---\n"
                    f"[ERROR: {r.error}]\n"
                )
            else:
                responses_text += (
                    f"\n--- Model: {r.model_id} ---\n"
                    f"{r.response_text}\n"
                )

        user_msg = (
            f"## Original User Prompt\n{prompt}\n\n"
            f"## Evaluation Weights\n{json.dumps(evaluation_weights)}\n\n"
            f"## Model Responses\n{responses_text}\n\n"
            f"Now evaluate each response according to the criteria."
        )

        resp = await self._client.generate(user_msg, system_prompt=EVALUATOR_SYSTEM_PROMPT)

        if resp.error:
            logger.warning("Evaluator LLM call failed: %s — using heuristic scores", resp.error)
            return self._fallback_evaluation(responses, evaluation_weights)

        try:
            text = resp.response_text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
            text = text.strip()

            result = json.loads(text)
            result = self._validate_evaluation(result, responses, evaluation_weights)
            logger.info(
                "Evaluator scored %d models — best: %s",
                len(result["evaluations"]),
                result.get("best_model", "unknown"),
            )
            return result
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("Evaluator parse failed (%s) — using heuristic", exc)
            return self._fallback_evaluation(responses, evaluation_weights)

    def _validate_evaluation(
        self,
        result: dict,
        responses: list[ModelResponse],
        weights: dict[str, float],
    ) -> dict[str, Any]:
        """Ensure the evaluation has the right structure."""
        evals = result.get("evaluations", [])
        valid_evals = []
        for ev in evals:
            for dim in ("accuracy", "completeness", "depth", "usefulness"):
                ev[dim] = max(0.0, min(10.0, float(ev.get(dim, 5.0))))
            ev["weighted_total"] = round(
                ev["accuracy"] * weights.get("accuracy", 0.25)
                + ev["completeness"] * weights.get("completeness", 0.25)
                + ev["depth"] * weights.get("depth", 0.25)
                + ev["usefulness"] * weights.get("usefulness", 0.25),
                3,
            )
            ev.setdefault("strengths", [])
            ev.setdefault("weaknesses", [])
            valid_evals.append(ev)

        result["evaluations"] = valid_evals

        # Determine best model
        if valid_evals:
            best = max(valid_evals, key=lambda e: e["weighted_total"])
            result["best_model"] = best.get("model_id", "unknown")

        result.setdefault("overall_feedback", "")
        result.setdefault("missing_insights", [])
        result.setdefault("hallucinations_found", [])
        return result

    @staticmethod
    def _fallback_evaluation(
        responses: list[ModelResponse],
        weights: dict[str, float],
    ) -> dict[str, Any]:
        """Heuristic fallback when the evaluator LLM is unavailable."""
        evals = []
        for r in responses:
            if r.error:
                score = EvaluationScore(
                    model_id=r.model_id,
                    accuracy=0, completeness=0, depth=0, usefulness=0,
                    weighted_total=0,
                    weaknesses=[f"API error: {r.error}"],
                )
            else:
                # Heuristic: longer, substantive responses score higher
                length = len(r.response_text)
                base = min(7.0, 3.0 + length / 500)
                score = EvaluationScore(
                    model_id=r.model_id,
                    accuracy=base,
                    completeness=base,
                    depth=base * 0.9,
                    usefulness=base,
                    weighted_total=round(
                        base * weights.get("accuracy", 0.25)
                        + base * weights.get("completeness", 0.25)
                        + base * 0.9 * weights.get("depth", 0.25)
                        + base * weights.get("usefulness", 0.25),
                        3,
                    ),
                    strengths=["Response received successfully"],
                    weaknesses=["Heuristic scoring — evaluator was unavailable"],
                )
            evals.append({
                "model_id": score.model_id,
                "accuracy": score.accuracy,
                "completeness": score.completeness,
                "depth": score.depth,
                "usefulness": score.usefulness,
                "weighted_total": score.weighted_total,
                "strengths": score.strengths,
                "weaknesses": score.weaknesses,
            })

        best_model = "unknown"
        if evals:
            best = max(evals, key=lambda e: e["weighted_total"])
            best_model = best["model_id"]

        return {
            "evaluations": evals,
            "overall_feedback": "Heuristic evaluation — evaluator model was unavailable.",
            "best_model": best_model,
            "missing_insights": [],
            "hallucinations_found": [],
        }

    @staticmethod
    def parse_scores(evaluation: dict[str, Any]) -> list[EvaluationScore]:
        """Convert evaluation dict to list of EvaluationScore dataclasses."""
        scores = []
        for ev in evaluation.get("evaluations", []):
            scores.append(
                EvaluationScore(
                    model_id=ev["model_id"],
                    accuracy=ev["accuracy"],
                    completeness=ev["completeness"],
                    depth=ev["depth"],
                    usefulness=ev["usefulness"],
                    weighted_total=ev["weighted_total"],
                    strengths=ev.get("strengths", []),
                    weaknesses=ev.get("weaknesses", []),
                )
            )
        return scores
