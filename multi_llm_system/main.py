"""FastAPI application — entry point for the Multi-LLM Orchestration System."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from multi_llm_system.core.orchestrator import Orchestrator
from multi_llm_system.utils import RunStore, SystemConfig, logger

# ---------------------------------------------------------------------------
# Load environment
# ---------------------------------------------------------------------------
load_dotenv()


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------

class TaskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=50_000, description="The user prompt to process")
    max_iterations: int = Field(default=3, ge=1, le=5, description="Number of refinement iterations (1-5)")


class ModelOutput(BaseModel):
    model_id: str
    response_text: str
    latency_ms: float
    error: str | None = None


class EvalScore(BaseModel):
    model_id: str
    accuracy: float
    completeness: float
    depth: float
    usefulness: float
    weighted_total: float


class IterationOutput(BaseModel):
    iteration: int
    prompt: str
    model_outputs: list[ModelOutput]
    evaluation_scores: list[EvalScore]
    refinement_notes: str


class TaskResponse(BaseModel):
    run_id: str
    final_answer: str
    task_type: str
    plan: dict[str, Any]
    iterations: list[IterationOutput]
    best_model: str
    total_duration_ms: float
    error: str | None = None


class RunSummary(BaseModel):
    run_id: str
    created_at: str
    prompt: str
    task_type: str | None
    duration_ms: float | None


class HealthResponse(BaseModel):
    status: str
    available_models: list[str]
    version: str


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------
_config: SystemConfig | None = None
_orchestrator: Orchestrator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _orchestrator
    _config = SystemConfig.from_env()
    _orchestrator = Orchestrator(_config)

    available = _config.get_available_models()
    logger.info(
        "System started — %d models available: %s",
        len(available),
        [m.value for m in available],
    )
    if not available:
        logger.warning(
            "No API keys configured! Set OPENAI_API_KEY, ANTHROPIC_API_KEY, "
            "and/or GEMINI_API_KEY in your environment or .env file."
        )
    yield
    logger.info("System shutting down")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Multi-LLM Consensus System",
    description=(
        "Orchestrates multiple LLMs (GPT, Claude, Gemini) with iterative "
        "refinement to produce high-quality synthesized answers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


_UI_HTML = (Path(__file__).parent / "ui.html").read_text()


@app.get("/", response_class=HTMLResponse)
async def ui():
    """Serve the web UI."""
    return _UI_HTML


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
    '<circle cx="50" cy="50" r="45" fill="#6c5ce7"/>'
    '<path d="M30 52l15 15 25-30" stroke="#fff" stroke-width="7" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)


@app.get("/favicon.ico")
async def favicon():
    """Serve an inline SVG favicon."""
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml")


@app.get("/health", response_model=HealthResponse)
async def health():
    """Check system health and available models."""
    available = _config.get_available_models() if _config else []
    return HealthResponse(
        status="ok",
        available_models=[m.value for m in available],
        version="1.0.0",
    )


@app.post("/run-task", response_model=TaskResponse)
async def run_task(request: TaskRequest):
    """
    Execute the full multi-LLM consensus pipeline.

    1. Plans execution strategy
    2. Queries multiple LLMs in parallel
    3. Evaluates and scores responses
    4. Iteratively refines the prompt
    5. Synthesizes the best final answer
    """
    if not _orchestrator or not _config:
        raise HTTPException(status_code=503, detail="System not initialized")

    available = _config.get_available_models()
    if not available:
        raise HTTPException(
            status_code=503,
            detail="No API keys configured. Set at least one of: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY",
        )

    logger.info("Received task: %.100s... (max_iterations=%d)", request.prompt, request.max_iterations)

    result = await _orchestrator.run(
        prompt=request.prompt,
        max_iterations=request.max_iterations,
    )

    return TaskResponse(**result)


@app.get("/runs", response_model=list[RunSummary])
async def list_runs(limit: int = 20):
    """List recent runs."""
    if not _config:
        raise HTTPException(status_code=503, detail="System not initialized")
    store = RunStore(_config.db_path)
    rows = store.list_recent(limit)
    return [RunSummary(**r) for r in rows]


@app.get("/runs/{run_id}")
async def get_run(run_id: str):
    """Retrieve full details of a specific run."""
    if not _config:
        raise HTTPException(status_code=503, detail="System not initialized")
    store = RunStore(_config.db_path)
    record = store.get(run_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return record


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    """Run the server directly with `python -m multi_llm_system.main`."""
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "multi_llm_system.main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
