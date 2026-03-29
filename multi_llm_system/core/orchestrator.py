"""Orchestrator — the central pipeline that ties everything together."""

from __future__ import annotations

import asyncio
from typing import Any

from multi_llm_system.agents.evaluator import Evaluator
from multi_llm_system.agents.planner import Planner
from multi_llm_system.agents.synthesizer import Synthesizer
from multi_llm_system.core.refinement import RefinementEngine
from multi_llm_system.models.base import BaseLLMClient
from multi_llm_system.models.registry import get_client
from multi_llm_system.utils import (
    EvaluationScore,
    IterationRecord,
    ModelID,
    ModelResponse,
    RunRecord,
    RunStore,
    SystemConfig,
    TaskType,
    Timer,
    logger,
)


class Orchestrator:
    """
    End-to-end pipeline:
      1. Planner generates execution plan
      2. For each iteration:
         a. Execute all models in parallel
         b. Evaluate responses
         c. Store results
         d. Refine prompt
      3. Final synthesis
    """

    def __init__(self, config: SystemConfig) -> None:
        self._config = config
        self._store = RunStore(config.db_path)

    async def run(self, prompt: str, max_iterations: int = 3) -> dict[str, Any]:
        """Execute the full consensus pipeline and return structured results."""
        run = RunRecord(original_prompt=prompt)
        overall_timer = Timer()

        with overall_timer:
            available_models = self._config.get_available_models()
            if not available_models:
                return self._error_response(run, "No API keys configured. Set at least one of OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY.")

            logger.info("Starting run %s with %d available models", run.run_id, len(available_models))

            # ── Step 1: Plan ──────────────────────────────────────────
            plan = await self._plan(prompt, available_models, max_iterations)
            run.plan = plan
            run.task_type = plan["task_type"]
            task_type = TaskType(plan["task_type"])

            target_models = [ModelID(m) for m in plan["models"]]
            iterations_needed = plan["iterations"]
            eval_weights = plan["evaluation_weights"]

            logger.info(
                "Plan: type=%s, models=%s, iterations=%d",
                task_type.value,
                [m.value for m in target_models],
                iterations_needed,
            )

            # ── Step 2: Iterative execution loop ──────────────────────
            current_prompt = prompt
            last_evaluation: dict[str, Any] = {}

            for i in range(1, iterations_needed + 1):
                logger.info("=== Iteration %d/%d ===", i, iterations_needed)

                # 2a. Execute all models in parallel
                responses = await self._execute_models(
                    current_prompt, target_models, task_type
                )

                # 2b. Evaluate
                evaluation = await self._evaluate(
                    current_prompt, responses, eval_weights
                )
                last_evaluation = evaluation
                scores = Evaluator.parse_scores(evaluation)

                # 2c. Record iteration
                refinement_notes = ""
                iter_record = IterationRecord(
                    iteration=i,
                    prompt=current_prompt,
                    responses=responses,
                    evaluations=scores,
                    refinement_notes="",
                )

                # 2d. Refine prompt (skip on last iteration)
                if i < iterations_needed:
                    current_prompt, refinement_notes = await self._refine(
                        current_prompt, evaluation, i
                    )
                    iter_record.refinement_notes = refinement_notes

                run.iterations.append(iter_record)

            # ── Step 3: Synthesize final answer ───────────────────────
            final_answer = await self._synthesize(
                prompt, run.iterations, last_evaluation
            )
            run.final_answer = final_answer

        run.total_duration_ms = overall_timer.elapsed_ms
        logger.info("Run %s completed in %.1f s", run.run_id, run.total_duration_ms / 1000)

        # Persist to DB
        self._store.save(run)

        return self._format_output(run, last_evaluation)

    # ──────────────────────────────────────────────────────────────────
    # Internal pipeline stages
    # ──────────────────────────────────────────────────────────────────

    async def _plan(
        self, prompt: str, available_models: list[ModelID], max_iterations: int
    ) -> dict[str, Any]:
        """Run the Planner agent."""
        planner_config = self._config.get_model_config(
            self._config.planner_model, TaskType.REASONING
        )
        client = get_client(self._config.planner_model, self._config, planner_config)
        try:
            planner = Planner(client)
            return await planner.plan(prompt, available_models, max_iterations)
        finally:
            await client.close()

    async def _execute_models(
        self,
        prompt: str,
        models: list[ModelID],
        task_type: TaskType,
    ) -> list[ModelResponse]:
        """Execute all target models in parallel."""
        clients: list[BaseLLMClient] = []
        for mid in models:
            mc = self._config.get_model_config(mid, task_type)
            clients.append(get_client(mid, self._config, mc))

        try:
            tasks = [c.generate(prompt) for c in clients]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            responses: list[ModelResponse] = []
            for mid, result in zip(models, results):
                if isinstance(result, Exception):
                    logger.error("Model %s raised exception: %s", mid.value, result)
                    responses.append(
                        ModelResponse(
                            model_id=mid.value,
                            response_text="",
                            latency_ms=0,
                            error=str(result),
                        )
                    )
                else:
                    responses.append(result)

            successful = sum(1 for r in responses if not r.error)
            logger.info(
                "Execution complete: %d/%d models responded successfully",
                successful,
                len(models),
            )
            return responses
        finally:
            await asyncio.gather(*(c.close() for c in clients), return_exceptions=True)

    async def _evaluate(
        self,
        prompt: str,
        responses: list[ModelResponse],
        eval_weights: dict[str, float],
    ) -> dict[str, Any]:
        """Run the Evaluator agent."""
        eval_config = self._config.get_model_config(
            self._config.evaluator_model, TaskType.REASONING
        )
        client = get_client(self._config.evaluator_model, self._config, eval_config)
        try:
            evaluator = Evaluator(client)
            return await evaluator.evaluate(prompt, responses, eval_weights)
        finally:
            await client.close()

    async def _refine(
        self, prompt: str, evaluation: dict[str, Any], iteration: int
    ) -> tuple[str, str]:
        """Run the Refinement engine."""
        # Reuse the planner model for refinement (it's fast + cheap)
        ref_config = self._config.get_model_config(
            self._config.planner_model, TaskType.REASONING
        )
        client = get_client(self._config.planner_model, self._config, ref_config)
        try:
            engine = RefinementEngine(client)
            return await engine.refine(prompt, evaluation, iteration)
        finally:
            await client.close()

    async def _synthesize(
        self,
        original_prompt: str,
        iterations: list[IterationRecord],
        final_evaluation: dict[str, Any],
    ) -> str:
        """Run the Synthesizer agent."""
        synth_config = self._config.get_model_config(
            self._config.synthesizer_model, TaskType.REASONING
        )
        client = get_client(self._config.synthesizer_model, self._config, synth_config)
        try:
            synthesizer = Synthesizer(client)
            return await synthesizer.synthesize(
                original_prompt, iterations, final_evaluation
            )
        finally:
            await client.close()

    # ──────────────────────────────────────────────────────────────────
    # Output formatting
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _format_output(run: RunRecord, last_evaluation: dict[str, Any]) -> dict[str, Any]:
        """Format the final response payload."""
        iterations_out = []
        for it in run.iterations:
            iterations_out.append({
                "iteration": it.iteration,
                "prompt": it.prompt,
                "model_outputs": [
                    {
                        "model_id": r.model_id,
                        "response_text": r.response_text[:500] + ("..." if len(r.response_text) > 500 else ""),
                        "latency_ms": r.latency_ms,
                        "error": r.error,
                    }
                    for r in it.responses
                ],
                "evaluation_scores": [
                    {
                        "model_id": e.model_id,
                        "accuracy": e.accuracy,
                        "completeness": e.completeness,
                        "depth": e.depth,
                        "usefulness": e.usefulness,
                        "weighted_total": e.weighted_total,
                    }
                    for e in it.evaluations
                ],
                "refinement_notes": it.refinement_notes,
            })

        return {
            "run_id": run.run_id,
            "final_answer": run.final_answer,
            "task_type": run.task_type,
            "plan": run.plan,
            "iterations": iterations_out,
            "best_model": last_evaluation.get("best_model", "unknown"),
            "total_duration_ms": round(run.total_duration_ms, 1),
        }

    @staticmethod
    def _error_response(run: RunRecord, message: str) -> dict[str, Any]:
        return {
            "run_id": run.run_id,
            "final_answer": "",
            "error": message,
            "task_type": "",
            "plan": {},
            "iterations": [],
            "best_model": "",
            "total_duration_ms": 0,
        }
