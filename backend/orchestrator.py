"""In-process batch orchestrator wiring L0-L7 with ThreadPoolExecutor and SQLite."""

from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from backend import db
from backend.config import ScoringConfig, load_scoring_config
from backend.layers.evaluator import ScoreResult, score
from backend.layers.extractor import extract_resume
from backend.layers.gate import check_integrity
from backend.layers.ingest import IngestError, ingest_file
from backend.layers.jd_analyzer import JDAnalysis, JDRequirement
from backend.layers.normalizer import (
    Taxonomy,
    normalize_extraction,
    save_emerging_skills,
)
from backend.layers.signals import build_candidate_features
from backend.layers.verifier import verify_claims
from backend.llm.client import LLMClient, OpenAICompatClient
from backend.schemas import CandidateFeatures, Flag

logger = logging.getLogger(__name__)


class BatchOrchestrator:
    """Manages async batch execution, overrides, and instant L7 rescoring."""

    def __init__(
        self,
        db_path: Path = db.DEFAULT_DB_PATH,
        *,
        max_workers: int = 4,
    ) -> None:
        self.db_path = Path(db_path)
        db.init_db(self.db_path)
        self.taxonomy = Taxonomy.from_json()
        self.base_config = load_scoring_config()
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    def _build_client(
        self,
        *,
        llm_mode: Literal["live", "cache_only", "off"],
    ) -> LLMClient | None:
        if llm_mode == "off":
            return None
        return OpenAICompatClient()

    def submit_batch(
        self,
        *,
        files: list[tuple[str, str, Path]],  # (candidate_id, filename, saved_path)
        jd_text: str,
        jd_analysis: JDAnalysis,
        llm_mode: Literal["live", "cache_only", "off"] = "off",
        client: LLMClient | None = None,
    ) -> str:
        """Create a batch record and schedule per-resume L0-L7 tasks in the thread pool."""
        batch_id = str(uuid.uuid4())
        db.create_batch(
            self.db_path,
            batch_id=batch_id,
            jd_text=jd_text,
            analysis_json=jd_analysis.model_dump_json(),
            total_files=len(files),
            llm_mode=llm_mode,
        )
        if not files:
            db.mark_batch_completed(self.db_path, batch_id)
            return batch_id

        active_client = client or self._build_client(llm_mode=llm_mode)

        for candidate_id, filename, path in files:
            self.executor.submit(
                self._process_one,
                batch_id=batch_id,
                candidate_id=candidate_id,
                filename=filename,
                file_path=path,
                jd=jd_analysis,
                llm_mode=llm_mode,
                client=active_client,
                skip_gate_block=False,
            )

        return batch_id

    def _process_one(
        self,
        *,
        batch_id: str,
        candidate_id: str,
        filename: str,
        file_path: Path,
        jd: JDAnalysis,
        llm_mode: Literal["live", "cache_only", "off"],
        client: LLMClient | None,
        skip_gate_block: bool,
    ) -> None:
        """Run L0-L7 for a single resume with strict failure isolation."""
        try:
            t0 = time.monotonic()
            ingest = ingest_file(file_path)
            db.record_span(
                self.db_path,
                batch_id=batch_id,
                candidate_id=candidate_id,
                stage="L0_ingest",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
            display_name = ingest.candidate_name or Path(filename).stem

            t1 = time.monotonic()
            gate = check_integrity(ingest)
            db.record_span(
                self.db_path,
                batch_id=batch_id,
                candidate_id=candidate_id,
                stage="L1_gate",
                latency_ms=(time.monotonic() - t1) * 1000.0,
            )

            if gate.status == "blocked" and not skip_gate_block:
                features = CandidateFeatures(
                    candidate_id=candidate_id,
                    flags=gate.flags,
                    stats={"filename": filename},
                    status="blocked",
                )
                db.save_candidate_record(
                    self.db_path,
                    batch_id=batch_id,
                    candidate_id=candidate_id,
                    filename=filename,
                    display_name=display_name,
                    file_path=str(file_path),
                    source_text=ingest.source_text,
                    features=features,
                    overridden=False,
                )
                return

            gate_flags = list(gate.flags)
            if skip_gate_block:
                gate_flags.append(
                    Flag(
                        id="OVERRIDE_UNBLOCKED",
                        severity="info",
                        points=0.0,
                        message="Recruiter overrode integrity block; included in ranking.",
                    )
                )

            ext = extract_resume(ingest, llm_mode=llm_mode, client=client)
            db.record_span(
                self.db_path,
                batch_id=batch_id,
                candidate_id=candidate_id,
                stage="L2_extract",
                latency_ms=float(ext.stats.get("latency_ms", 0.0)),
                cache_hit=bool(ext.stats.get("cache_hit", False)),
            )

            norm = normalize_extraction(ext.extraction, taxonomy=self.taxonomy)
            if norm.emerging_skills:
                save_emerging_skills(self.db_path, norm.emerging_skills)

            jd_skill_ids = {r.canonical_id for r in jd.requirements if r.canonical_id}
            ver = verify_claims(
                ext.extraction,
                norm,
                ingest.source_text,
                taxonomy=self.taxonomy,
                config=self.base_config,
                jd_skill_ids=jd_skill_ids,
            )
            features = build_candidate_features(
                candidate_id,
                ext.extraction,
                ver,
                norm,
                ingest.source_text,
                gate_flags=gate_flags,
                extraction_flags=ext.flags,
                extraction_stats=ext.stats,
                status=ext.status,
            )
            score_res = score(features, jd, self.base_config, taxonomy=self.taxonomy)

            db.save_candidate_record(
                self.db_path,
                batch_id=batch_id,
                candidate_id=candidate_id,
                filename=filename,
                display_name=display_name,
                file_path=str(file_path),
                source_text=ingest.source_text,
                features=features,
                overridden=skip_gate_block,
            )
            db.save_score_result(
                self.db_path,
                batch_id=batch_id,
                candidate_id=candidate_id,
                score_result=score_res,
            )
        except IngestError as exc:
            logger.warning("candidate=%s ingest_failed err=%s", candidate_id, exc)
            self._save_failed(batch_id, candidate_id, filename, file_path, str(exc))
        except Exception as exc:  # noqa: BLE001 — isolate per-resume failures from the batch
            logger.warning("candidate=%s failed err=%s", candidate_id, type(exc).__name__)
            self._save_failed(
                batch_id, candidate_id, filename, file_path, type(exc).__name__
            )
        finally:
            if not skip_gate_block:
                db.increment_batch_completed(self.db_path, batch_id)

    def _save_failed(
        self,
        batch_id: str,
        candidate_id: str,
        filename: str,
        file_path: Path,
        error_msg: str,
    ) -> None:
        features = CandidateFeatures(
            candidate_id=candidate_id,
            flags=[
                Flag(
                    id="PIPELINE_ERROR",
                    severity="warning",
                    points=0.0,
                    message=f"Processing failed: {error_msg}",
                )
            ],
            status="failed",
        )
        db.save_candidate_record(
            self.db_path,
            batch_id=batch_id,
            candidate_id=candidate_id,
            filename=filename,
            display_name=Path(filename).stem,
            file_path=str(file_path),
            source_text="",
            features=features,
            error_message=error_msg,
        )

    def override_unblock(
        self,
        batch_id: str,
        candidate_id: str,
        *,
        llm_mode: Literal["live", "cache_only", "off"] | None = None,
    ) -> bool:
        """Override an integrity block for one candidate and run L2-L7."""
        batch = db.get_batch(self.db_path, batch_id)
        cand = db.get_candidate_record(self.db_path, batch_id, candidate_id)
        jd_raw = db.get_jd_analysis_json(self.db_path, batch_id)
        if batch is None or cand is None or jd_raw is None:
            return False

        db.record_override(
            self.db_path, batch_id=batch_id, candidate_id=candidate_id, action="unblock"
        )
        mode: Literal["live", "cache_only", "off"] = llm_mode or batch["llm_mode"]  # type: ignore[assignment]
        client = self._build_client(llm_mode=mode)
        jd = JDAnalysis.model_validate_json(jd_raw)

        self._process_one(
            batch_id=batch_id,
            candidate_id=candidate_id,
            filename=cand["filename"],
            file_path=Path(cand["file_path"]),
            jd=jd,
            llm_mode=mode,
            client=client,
            skip_gate_block=True,
        )
        return True

    def rescore_batch(
        self,
        batch_id: str,
        *,
        weights: dict[str, float] | None = None,
        thresholds: dict[str, float] | None = None,
        requirements: list[JDRequirement] | None = None,
    ) -> list[dict[str, Any]]:
        """Instantly re-evaluate stored CandidateFeatures using L7 only (no L0-L6)."""
        jd_raw = db.get_jd_analysis_json(self.db_path, batch_id)
        if jd_raw is None:
            return []
        jd = JDAnalysis.model_validate_json(jd_raw)
        if requirements is not None:
            jd = jd.model_copy(update={"requirements": requirements})
            db.update_jd_requirements(self.db_path, batch_id, requirements)

        cfg: ScoringConfig = self.base_config.model_copy(deep=True)
        if weights:
            if "skill_fit" in weights:
                cfg.weights.skill_fit = float(weights["skill_fit"])
            if "experience" in weights:
                cfg.weights.experience = float(weights["experience"])
            if "oss" in weights:
                cfg.weights.oss = float(weights["oss"])
        if thresholds:
            if "strong" in thresholds:
                cfg.tiers.strong = float(thresholds["strong"])
            if "possible" in thresholds:
                cfg.tiers.possible = float(thresholds["possible"])

        rows = db.get_batch_candidates(self.db_path, batch_id)
        rescored: list[dict[str, Any]] = []
        for row in rows:
            if row["status"] in {"blocked", "failed"}:
                continue
            features = CandidateFeatures.model_validate_json(row["features_json"])
            res: ScoreResult = score(features, jd, cfg, taxonomy=self.taxonomy)
            db.save_score_result(
                self.db_path,
                batch_id=batch_id,
                candidate_id=row["candidate_id"],
                score_result=res,
            )
            rescored.append({"candidate_id": row["candidate_id"], "score": res.model_dump()})
        return rescored
