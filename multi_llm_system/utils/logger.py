"""Structured logging and SQLite persistence for the orchestration system."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator


# ---------------------------------------------------------------------------
# Structured Python logger
# ---------------------------------------------------------------------------

def setup_logger(log_dir: str = "logs") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("consensus")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)

    # File handler — verbose
    fh = logging.FileHandler(
        os.path.join(log_dir, f"run_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.log")
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )

    # Console handler — concise
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)-7s | %(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


logger = setup_logger()


# ---------------------------------------------------------------------------
# Data classes for structured records
# ---------------------------------------------------------------------------

@dataclass
class ModelResponse:
    model_id: str
    response_text: str
    latency_ms: float
    token_count: int | None = None
    error: str | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class EvaluationScore:
    model_id: str
    accuracy: float
    completeness: float
    depth: float
    usefulness: float
    weighted_total: float
    weaknesses: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)


@dataclass
class IterationRecord:
    iteration: int
    prompt: str
    responses: list[ModelResponse]
    evaluations: list[EvaluationScore]
    refinement_notes: str = ""


@dataclass
class RunRecord:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    original_prompt: str = ""
    task_type: str = ""
    plan: dict[str, Any] = field(default_factory=dict)
    iterations: list[IterationRecord] = field(default_factory=list)
    final_answer: str = ""
    total_duration_ms: float = 0.0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# SQLite persistence
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    prompt       TEXT NOT NULL,
    task_type    TEXT,
    plan_json    TEXT,
    final_answer TEXT,
    duration_ms  REAL,
    full_record  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);
"""


class RunStore:
    """Lightweight SQLite store for run records."""

    def __init__(self, db_path: str = "consensus.db"):
        self._db_path = db_path
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def save(self, record: RunRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs
                    (run_id, created_at, prompt, task_type, plan_json,
                     final_answer, duration_ms, full_record)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.created_at,
                    record.original_prompt,
                    record.task_type,
                    json.dumps(record.plan),
                    record.final_answer,
                    record.total_duration_ms,
                    json.dumps(asdict(record), default=str),
                ),
            )
        logger.info("Run %s persisted to database", record.run_id)

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT full_record FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row:
            return json.loads(row["full_record"])
        return None

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, prompt, task_type, duration_ms
                FROM runs ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


class Timer:
    """Simple context-manager timer returning elapsed milliseconds."""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
