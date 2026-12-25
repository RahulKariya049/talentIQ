"""FastAPI application factory for TalentIQ v2."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend import db
from backend.api.errors import register_exception_handlers
from backend.api.routes import router
from backend.orchestrator import BatchOrchestrator


def create_app(
    *,
    db_path: Path | None = None,
    upload_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the TalentIQ v2 FastAPI application."""
    app = FastAPI(title="TalentIQ — Recruiter Shortlisting API", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(app)

    resolved_db = db_path or Path(os.environ.get("TALENTIQ_DB_PATH", str(db.DEFAULT_DB_PATH)))
    resolved_uploads = upload_dir or Path("uploads")
    resolved_uploads.mkdir(parents=True, exist_ok=True)

    app.state.orchestrator = BatchOrchestrator(db_path=resolved_db)
    app.state.upload_dir = resolved_uploads
    app.include_router(router)
    return app


app = create_app()
