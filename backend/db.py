"""Idempotent SQLite persistence for TalentIQ v2 batches, features, results, and spans."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from backend.layers.evaluator import ScoreResult
from backend.layers.jd_analyzer import JDRequirement
from backend.schemas import CandidateFeatures

DEFAULT_DB_PATH = Path("talentiq_v2.db")

_db_lock = threading.Lock()


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create all v2 SQLite tables idempotently."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _db_lock, _connect(db_path) as conn:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS batches (
                id TEXT PRIMARY KEY,
                jd_text TEXT NOT NULL,
                status TEXT NOT NULL,
                total_files INTEGER NOT NULL,
                completed_files INTEGER NOT NULL DEFAULT 0,
                llm_mode TEXT NOT NULL DEFAULT 'off',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS jd_requirements (
                batch_id TEXT PRIMARY KEY,
                analysis_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS candidates (
                batch_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                display_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                source_text TEXT NOT NULL DEFAULT '',
                features_json TEXT NOT NULL,
                status TEXT NOT NULL,
                overridden INTEGER NOT NULL DEFAULT 0,
                error_message TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (batch_id, candidate_id)
            );

            CREATE TABLE IF NOT EXISTS results (
                batch_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                score_json TEXT NOT NULL,
                PRIMARY KEY (batch_id, candidate_id)
            );

            CREATE TABLE IF NOT EXISTS overrides (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                action TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS emerging_skills (
                normalized TEXT PRIMARY KEY,
                raw TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 1,
                last_section TEXT NOT NULL DEFAULT 'unknown'
            );

            CREATE TABLE IF NOT EXISTS spans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.commit()


def create_batch(
    db_path: Path,
    *,
    batch_id: str,
    jd_text: str,
    analysis_json: str,
    total_files: int,
    llm_mode: str,
) -> None:
    with _db_lock, _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO batches (id, jd_text, status, total_files, completed_files, llm_mode)
            VALUES (?, ?, 'processing', ?, 0, ?)
            """,
            (batch_id, jd_text, total_files, llm_mode),
        )
        conn.execute(
            "INSERT INTO jd_requirements (batch_id, analysis_json) VALUES (?, ?)",
            (batch_id, analysis_json),
        )
        conn.commit()


def save_candidate_record(
    db_path: Path,
    *,
    batch_id: str,
    candidate_id: str,
    filename: str,
    display_name: str,
    file_path: str,
    source_text: str,
    features: CandidateFeatures,
    overridden: bool = False,
    error_message: str = "",
) -> None:
    with _db_lock, _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO candidates
            (batch_id, candidate_id, filename, display_name, file_path,
             source_text, features_json, status, overridden, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_id,
                candidate_id,
                filename,
                display_name,
                file_path,
                source_text,
                features.model_dump_json(),
                features.status,
                1 if overridden else 0,
                error_message,
            ),
        )
        conn.commit()


def save_score_result(
    db_path: Path,
    *,
    batch_id: str,
    candidate_id: str,
    score_result: ScoreResult,
) -> None:
    with _db_lock, _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO results (batch_id, candidate_id, score_json)
            VALUES (?, ?, ?)
            """,
            (batch_id, candidate_id, score_result.model_dump_json()),
        )
        conn.commit()


def increment_batch_completed(db_path: Path, batch_id: str) -> None:
    with _db_lock, _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE batches
            SET completed_files = completed_files + 1,
                status = CASE
                    WHEN completed_files + 1 >= total_files THEN 'completed'
                    ELSE 'processing'
                END
            WHERE id = ?
            """,
            (batch_id,),
        )
        conn.commit()


def mark_batch_completed(db_path: Path, batch_id: str) -> None:
    with _db_lock, _connect(db_path) as conn:
        conn.execute("UPDATE batches SET status = 'completed' WHERE id = ?", (batch_id,))
        conn.commit()


def record_span(
    db_path: Path,
    *,
    batch_id: str,
    candidate_id: str,
    stage: str,
    latency_ms: float,
    cache_hit: bool = False,
) -> None:
    with _db_lock, _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO spans (batch_id, candidate_id, stage, latency_ms, cache_hit)
            VALUES (?, ?, ?, ?, ?)
            """,
            (batch_id, candidate_id, stage, latency_ms, 1 if cache_hit else 0),
        )
        conn.commit()


def record_override(
    db_path: Path, *, batch_id: str, candidate_id: str, action: str
) -> None:
    with _db_lock, _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO overrides (batch_id, candidate_id, action) VALUES (?, ?, ?)",
            (batch_id, candidate_id, action),
        )
        conn.commit()


def update_jd_requirements(
    db_path: Path, batch_id: str, requirements: list[JDRequirement]
) -> None:
    with _db_lock, _connect(db_path) as conn:
        row = conn.execute(
            "SELECT analysis_json FROM jd_requirements WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        if row is None:
            return
        data = json.loads(row["analysis_json"])
        data["requirements"] = [r.model_dump() for r in requirements]
        conn.execute(
            "UPDATE jd_requirements SET analysis_json = ? WHERE batch_id = ?",
            (json.dumps(data), batch_id),
        )
        conn.commit()


def get_batch(db_path: Path, batch_id: str) -> dict[str, Any] | None:
    with _db_lock, _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
        return dict(row) if row else None


def get_jd_analysis_json(db_path: Path, batch_id: str) -> str | None:
    with _db_lock, _connect(db_path) as conn:
        row = conn.execute(
            "SELECT analysis_json FROM jd_requirements WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        return str(row["analysis_json"]) if row else None


def get_batch_candidates(db_path: Path, batch_id: str) -> list[dict[str, Any]]:
    with _db_lock, _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.*, r.score_json
            FROM candidates c
            LEFT JOIN results r
              ON c.batch_id = r.batch_id AND c.candidate_id = r.candidate_id
            WHERE c.batch_id = ?
            ORDER BY c.rowid ASC
            """,
            (batch_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def get_candidate_record(
    db_path: Path, batch_id: str, candidate_id: str
) -> dict[str, Any] | None:
    with _db_lock, _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT c.*, r.score_json
            FROM candidates c
            LEFT JOIN results r
              ON c.batch_id = r.batch_id AND c.candidate_id = r.candidate_id
            WHERE c.batch_id = ? AND c.candidate_id = ?
            """,
            (batch_id, candidate_id),
        ).fetchone()
        return dict(row) if row else None
