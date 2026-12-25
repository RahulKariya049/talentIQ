"""FastAPI route definitions for TalentIQ v2."""

from __future__ import annotations

import csv
import io
import json
import os
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from backend import db
from backend.api.errors import APIError
from backend.config import load_scoring_config
from backend.layers.evaluator import score
from backend.layers.extractor import extract_resume
from backend.layers.gate import check_integrity
from backend.layers.ingest import ALLOWED_EXTENSIONS, IngestError, ingest_file
from backend.layers.jd_analyzer import JDAnalysis, JDRequirement, analyze_jd
from backend.layers.normalizer import Taxonomy, normalize_extraction
from backend.layers.signals import build_candidate_features
from backend.layers.verifier import verify_claims
from backend.llm.client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    OpenAICompatClient,
    load_env_file,
)
from backend.orchestrator import BatchOrchestrator
from backend.schemas import CandidateFeatures

router = APIRouter()
MAX_BATCH_FILES = 100


class AnalyzeJDRequest(BaseModel):
    text: str = Field(min_length=1)


class RescoreRequest(BaseModel):
    weights: dict[str, float] | None = None
    thresholds: dict[str, float] | None = None
    requirements: list[JDRequirement] | None = None


class OverrideRequest(BaseModel):
    action: Literal["unblock"]


def _get_orchestrator(request: Request) -> BatchOrchestrator:
    return request.app.state.orchestrator


def _get_upload_dir(request: Request) -> Path:
    upload_dir: Path = request.app.state.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def _build_ranked_and_blocked(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for row in rows:
        features = CandidateFeatures.model_validate_json(row["features_json"])
        status = row["status"]
        if status == "blocked":
            blocked.append(
                {
                    "candidate_id": row["candidate_id"],
                    "display_name": row["display_name"],
                    "filename": row["filename"],
                    "status": status,
                    "flags": [f.model_dump() for f in features.flags],
                }
            )
        elif status == "failed":
            failed.append(
                {
                    "candidate_id": row["candidate_id"],
                    "display_name": row["display_name"],
                    "filename": row["filename"],
                    "status": status,
                    "error": row.get("error_message") or "Processing failed",
                }
            )
        else:
            score_data = json.loads(row["score_json"]) if row["score_json"] else None
            if score_data is None:
                continue
            top_reasons = [
                f"{item['component']}: {item['points']:+g} ({item['reason']})"
                for item in score_data.get("items", [])[:3]
            ]
            ranked.append(
                {
                    "candidate_id": row["candidate_id"],
                    "display_name": row["display_name"],
                    "filename": row["filename"],
                    "status": status,
                    "overridden": bool(row["overridden"]),
                    "final_score": score_data["final_score"],
                    "tier": score_data["tier"],
                    "skill_fit": score_data["skill_fit"],
                    "experience_score": score_data["experience_score"],
                    "oss_score": score_data["oss_score"],
                    "penalties_applied": score_data["penalties_applied"],
                    "must_have_capped": score_data.get("must_have_capped", False),
                    "top_reasons": top_reasons,
                    "flags": [f.model_dump() for f in features.flags],
                }
            )

    ranked.sort(key=lambda item: item["final_score"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return {"ranked": ranked, "blocked": blocked, "failed": failed}


@router.get("/")
async def serve_frontend() -> FileResponse:
    return FileResponse("frontend/index.html")


@router.get("/api/v1/health")
async def health() -> dict[str, Any]:
    load_env_file()
    return {
        "status": "ok",
        "service": "TalentIQ",
        "version": "2.0",
        "llm_mode": os.environ.get("LLM_MODE", "live"),
        "llm_model": os.environ.get("LLM_MODEL", DEFAULT_MODEL),
        "llm_base_url": os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        "api_key_configured": bool(os.environ.get("LLM_API_KEY", "").strip()),
    }


@router.get("/api/v1/skills/taxonomy")
async def get_taxonomy(
    request: Request,
    q: str = Query(default="", description="Optional search substring"),
) -> dict[str, Any]:
    tax: Taxonomy = _get_orchestrator(request).taxonomy
    query = q.strip().lower()
    entries = tax.entries
    if query:
        entries = [
            e
            for e in entries
            if query in e.label.lower()
            or query in e.id.lower()
            or any(query in a.lower() for a in e.aliases)
        ]
    return {
        "total": len(entries),
        "skills": [e.model_dump() for e in entries],
    }


@router.post("/api/v1/jd/analyze")
async def analyze_jd_endpoint(
    payload: AnalyzeJDRequest, request: Request
) -> dict[str, Any]:
    tax = _get_orchestrator(request).taxonomy
    analysis = analyze_jd(payload.text, taxonomy=tax)
    return analysis.model_dump()


@router.post("/api/v1/parse")
async def parse_single_resume(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    job_description: Annotated[str, Form()] = "",
) -> dict[str, Any]:
    filename = file.filename or "resume.txt"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise APIError(400, "UNSUPPORTED_FILE", f"Unsupported file extension: {suffix}")

    upload_dir = _get_upload_dir(request)
    cid = str(uuid.uuid4())[:10]
    tmp_path = upload_dir / f"parse_{cid}{suffix}"
    tmp_path.write_bytes(await file.read())

    try:
        ingest = ingest_file(tmp_path)
    except IngestError as exc:
        raise APIError(400, "INGEST_ERROR", str(exc)) from exc

    gate = check_integrity(ingest)
    if gate.status == "blocked":
        return {
            "candidate_id": cid,
            "display_name": ingest.candidate_name or Path(filename).stem,
            "status": "blocked",
            "flags": [f.model_dump() for f in gate.flags],
        }

    load_env_file()
    mode = os.environ.get("LLM_MODE", "off").strip().lower()
    if mode not in {"live", "cache_only", "off"}:
        mode = "off"
    client = None if mode == "off" else OpenAICompatClient()
    tax = _get_orchestrator(request).taxonomy
    cfg = load_scoring_config()
    ext = extract_resume(ingest, llm_mode=mode, client=client)  # type: ignore[arg-type]
    norm = normalize_extraction(ext.extraction, taxonomy=tax)
    jd = analyze_jd(job_description, taxonomy=tax) if job_description.strip() else JDAnalysis()
    ver = verify_claims(
        ext.extraction,
        norm,
        ingest.source_text,
        taxonomy=tax,
        config=cfg,
        jd_skill_ids={r.canonical_id for r in jd.requirements if r.canonical_id},
    )
    features = build_candidate_features(
        cid,
        ext.extraction,
        ver,
        norm,
        ingest.source_text,
        gate_flags=gate.flags,
        extraction_flags=ext.flags,
        extraction_stats=ext.stats,
        status=ext.status,
    )
    score_res = score(features, jd, cfg, taxonomy=tax)
    return {
        "candidate_id": cid,
        "display_name": ingest.candidate_name or Path(filename).stem,
        "status": features.status,
        "features": features.model_dump(),
        "score": score_res.model_dump(),
    }


@router.post("/api/v1/batches")
async def create_batch_endpoint(
    request: Request,
    files: Annotated[list[UploadFile], File(...)],
    jd_text: Annotated[str, Form()],
    requirements: Annotated[str, Form()] = "",
    llm_mode: Annotated[str, Form()] = "",
) -> dict[str, Any]:
    if not files:
        raise APIError(400, "NO_FILES", "At least one resume file is required.")
    if len(files) > MAX_BATCH_FILES:
        raise APIError(400, "TOO_MANY_FILES", f"Maximum {MAX_BATCH_FILES} files per batch.")
    if not jd_text.strip():
        raise APIError(400, "EMPTY_JD", "Job description text is required.")

    orch = _get_orchestrator(request)
    jd_analysis = analyze_jd(jd_text, taxonomy=orch.taxonomy)
    if requirements.strip():
        try:
            raw_reqs = json.loads(requirements)
            parsed_reqs = [JDRequirement.model_validate(item) for item in raw_reqs]
            jd_analysis = jd_analysis.model_copy(update={"requirements": parsed_reqs})
        except Exception as exc:
            raise APIError(400, "INVALID_REQUIREMENTS", f"Invalid requirements JSON: {exc}") from exc

    load_env_file()
    mode = (llm_mode or os.environ.get("LLM_MODE", "off")).strip().lower()
    if mode not in {"live", "cache_only", "off"}:
        raise APIError(400, "INVALID_LLM_MODE", f"Unsupported llm_mode: {mode}")

    upload_dir = _get_upload_dir(request)
    batch_files: list[tuple[str, str, Path]] = []
    for up in files:
        fname = up.filename or "resume.txt"
        suffix = Path(fname).suffix.lower() or ".bin"
        cid = str(uuid.uuid4())[:10]
        dest = upload_dir / f"{cid}_{Path(fname).stem}{suffix}"
        dest.write_bytes(await up.read())
        batch_files.append((cid, fname, dest))

    batch_id = orch.submit_batch(
        files=batch_files,
        jd_text=jd_text,
        jd_analysis=jd_analysis,
        llm_mode=mode,  # type: ignore[arg-type]
    )
    return {"batch_id": batch_id, "total_files": len(batch_files)}


@router.get("/api/v1/batches/{batch_id}")
async def get_batch_status(batch_id: str, request: Request) -> dict[str, Any]:
    orch = _get_orchestrator(request)
    batch = db.get_batch(orch.db_path, batch_id)
    if batch is None:
        raise APIError(404, "BATCH_NOT_FOUND", f"Batch {batch_id} not found.")
    rows = db.get_batch_candidates(orch.db_path, batch_id)
    counts: dict[str, int] = {"ok": 0, "degraded": 0, "blocked": 0, "failed": 0}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {
        "batch_id": batch_id,
        "status": batch["status"],
        "total_files": batch["total_files"],
        "completed_files": batch["completed_files"],
        "llm_mode": batch["llm_mode"],
        "counts_by_status": counts,
        "candidates": [
            {
                "candidate_id": r["candidate_id"],
                "filename": r["filename"],
                "display_name": r["display_name"],
                "status": r["status"],
                "overridden": bool(r["overridden"]),
            }
            for r in rows
        ],
    }


@router.get("/api/v1/batches/{batch_id}/results")
async def get_batch_results(batch_id: str, request: Request) -> dict[str, Any]:
    orch = _get_orchestrator(request)
    batch = db.get_batch(orch.db_path, batch_id)
    if batch is None:
        raise APIError(404, "BATCH_NOT_FOUND", f"Batch {batch_id} not found.")
    rows = db.get_batch_candidates(orch.db_path, batch_id)
    grouped = _build_ranked_and_blocked(rows)
    jd_raw = db.get_jd_analysis_json(orch.db_path, batch_id)
    return {
        "batch_id": batch_id,
        "status": batch["status"],
        "total_files": batch["total_files"],
        "completed_files": batch["completed_files"],
        "jd_analysis": json.loads(jd_raw) if jd_raw else None,
        **grouped,
    }


@router.get("/api/v1/batches/{batch_id}/candidates/{cid}")
async def get_candidate_detail(batch_id: str, cid: str, request: Request) -> dict[str, Any]:
    orch = _get_orchestrator(request)
    row = db.get_candidate_record(orch.db_path, batch_id, cid)
    if row is None:
        raise APIError(404, "CANDIDATE_NOT_FOUND", f"Candidate {cid} not found in batch {batch_id}.")
    features = CandidateFeatures.model_validate_json(row["features_json"])
    score_data = json.loads(row["score_json"]) if row["score_json"] else None
    return {
        "batch_id": batch_id,
        "candidate_id": cid,
        "display_name": row["display_name"],
        "filename": row["filename"],
        "status": row["status"],
        "overridden": bool(row["overridden"]),
        "source_text": row["source_text"],
        "features": features.model_dump(),
        "score": score_data,
    }


@router.post("/api/v1/batches/{batch_id}/rescore")
async def rescore_batch_endpoint(
    batch_id: str, payload: RescoreRequest, request: Request
) -> dict[str, Any]:
    orch = _get_orchestrator(request)
    if db.get_batch(orch.db_path, batch_id) is None:
        raise APIError(404, "BATCH_NOT_FOUND", f"Batch {batch_id} not found.")
    orch.rescore_batch(
        batch_id,
        weights=payload.weights,
        thresholds=payload.thresholds,
        requirements=payload.requirements,
    )
    return await get_batch_results(batch_id, request)


@router.post("/api/v1/batches/{batch_id}/candidates/{cid}/override")
async def override_candidate_endpoint(
    batch_id: str, cid: str, payload: OverrideRequest, request: Request
) -> dict[str, Any]:
    del payload  # action == "unblock" validated by Pydantic
    orch = _get_orchestrator(request)
    ok = orch.override_unblock(batch_id, cid)
    if not ok:
        raise APIError(404, "CANDIDATE_NOT_FOUND", f"Candidate {cid} not found in batch {batch_id}.")
    return await get_candidate_detail(batch_id, cid, request)


@router.get("/api/v1/batches/{batch_id}/export.csv")
async def export_batch_csv(batch_id: str, request: Request) -> PlainTextResponse:
    orch = _get_orchestrator(request)
    if db.get_batch(orch.db_path, batch_id) is None:
        raise APIError(404, "BATCH_NOT_FOUND", f"Batch {batch_id} not found.")
    rows = db.get_batch_candidates(orch.db_path, batch_id)
    grouped = _build_ranked_and_blocked(rows)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "rank",
            "candidate_id",
            "display_name",
            "filename",
            "final_score",
            "tier",
            "status",
            "overridden",
            "skill_fit",
            "experience_score",
            "oss_score",
            "penalties_applied",
            "flags",
        ]
    )
    for item in grouped["ranked"]:
        flag_ids = ";".join(f["id"] for f in item["flags"])
        writer.writerow(
            [
                item["rank"],
                item["candidate_id"],
                item["display_name"],
                item["filename"],
                item["final_score"],
                item["tier"],
                item["status"],
                item["overridden"],
                item["skill_fit"],
                item["experience_score"],
                item["oss_score"],
                item["penalties_applied"],
                flag_ids,
            ]
        )

    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="talentiq_{batch_id[:8]}.csv"'},
    )
