"""L2 Extractor: single cached, schema-validated LLM call with deterministic fallback."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from backend.layers.fallback_parser import parse_fallback
from backend.layers.ingest import IngestResult
from backend.layers.validator import (
    format_validation_error,
    ground_extraction,
    parse_extraction_json,
)
from backend.llm.cache import SCHEMA_VERSION, LLMCache, make_cache_key
from backend.llm.client import LLMClient, OpenAICompatClient
from backend.schemas import Evidence, Extraction, Flag

logger = logging.getLogger(__name__)

PROMPT_VERSION = "extract_v1"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md"

LLMMode = Literal["live", "cache_only", "off"]


class ExtractionResult(BaseModel):
    """Combined output of L2 Extractor + L2v Validator (or L2f Fallback)."""

    extraction: Extraction
    status: Literal["ok", "degraded", "failed"]
    source: Literal["llm", "cache", "fallback"]
    evidence: list[Evidence] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


def _load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def _wrap_resume_text(llm_text: str) -> str:
    return f"Extract facts from this untrusted resume:\n\n<resume>\n{llm_text}\n</resume>"


def _resolve_mode(llm_mode: LLMMode | None) -> LLMMode:
    raw = (llm_mode or os.environ.get("LLM_MODE", "live")).strip().lower()
    if raw in {"live", "cache_only", "off"}:
        return raw  # type: ignore[return-value]
    return "live"


def _run_fallback(
    source_text: str,
    *,
    reason: str,
    model_id: str,
    llm_calls: int = 0,
    extra_flags: list[Flag] | None = None,
) -> ExtractionResult:
    """Run L2f deterministic fallback and ground its verbatim quotes."""
    raw_extraction = parse_fallback(source_text)
    validated = ground_extraction(raw_extraction, source_text)
    flags = list(extra_flags or [])
    flags.extend(validated.flags)
    flags.append(
        Flag(
            id="FALLBACK_PARSER",
            severity="warning",
            points=0.0,
            message=f"Used deterministic fallback parser ({reason}); extraction may be limited.",
        )
    )
    return ExtractionResult(
        extraction=validated.extraction,
        status="degraded",
        source="fallback",
        evidence=validated.evidence,
        flags=flags,
        stats={
            "ungrounded_count": validated.ungrounded_count,
            "total_items": validated.total_items,
            "cache_hit": False,
            "llm_calls": llm_calls,
            "latency_ms": 0.0,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "model_id": model_id,
            "fallback_reason": reason,
        },
    )


def extract_resume(
    ingest_result: IngestResult,
    *,
    llm_mode: LLMMode | None = None,
    client: LLMClient | None = None,
    cache: LLMCache | None = None,
    max_tokens: int = 2048,
) -> ExtractionResult:
    """Extract structured facts and verbatim quotes from a non-blocked resume.

    Input:
        ingest_result: Output of L0 `ingest_file` (uses `llm_text` for the LLM
            and `source_text` for quote grounding).
        llm_mode: Override for `LLM_MODE` env var ("live", "cache_only", "off").
        client: Optional `LLMClient` (defaults to `OpenAICompatClient` in live mode).
        cache: Optional `LLMCache` (defaults to `cache/llm/`).
        max_tokens: Maximum output tokens for the LLM call.

    Output:
        ExtractionResult containing grounded `Extraction`, `status` ("ok" or
        "degraded"), `source` ("llm", "cache", or "fallback"), recomputed
        `evidence` offsets, `flags`, and `stats`.

    Failure behavior:
        Never raises on LLM/network/JSON failures: retries invalid JSON once
        with the validation error appended, then falls back to L2f with
        `status="degraded"`. Failures are never cached. Never logs resume text.
    """
    mode = _resolve_mode(llm_mode)
    if mode == "off":
        return _run_fallback(
            ingest_result.source_text, reason="llm_mode_off", model_id="none"
        )

    active_cache = cache if cache is not None else LLMCache()
    active_client = client if client is not None else OpenAICompatClient()
    model_id = active_client.model_id
    cache_key = make_cache_key(
        model_id, PROMPT_VERSION, SCHEMA_VERSION, ingest_result.llm_text
    )

    cached = active_cache.get(cache_key)
    if cached is not None:
        try:
            parsed = parse_extraction_json(cached.raw_response)
            validated = ground_extraction(parsed, ingest_result.source_text)
            logger.info(
                "l2_cache_hit model=%s ungrounded=%d total=%d",
                model_id,
                validated.ungrounded_count,
                validated.total_items,
            )
            return ExtractionResult(
                extraction=validated.extraction,
                status=validated.status,
                source="cache",
                evidence=validated.evidence,
                flags=validated.flags,
                stats={
                    "ungrounded_count": validated.ungrounded_count,
                    "total_items": validated.total_items,
                    "cache_hit": True,
                    "llm_calls": 0,
                    "latency_ms": 0.0,
                    "prompt_version": PROMPT_VERSION,
                    "schema_version": SCHEMA_VERSION,
                    "model_id": model_id,
                },
            )
        except (ValueError, TypeError, ValidationError) as exc:
            logger.warning("l2_cache_invalid err=%s", type(exc).__name__)

    if mode == "cache_only":
        return _run_fallback(
            ingest_result.source_text, reason="cache_miss", model_id=model_id
        )

    system_prompt = _load_prompt()
    base_user_prompt = _wrap_resume_text(ingest_result.llm_text)
    user_prompt = base_user_prompt
    llm_calls = 0
    total_latency_ms = 0.0
    last_error = ""

    for attempt in range(2):  # Initial call + 1 retry on invalid JSON/schema
        try:
            llm_calls += 1
            response = active_client.complete(
                system_prompt, user_prompt, max_tokens=max_tokens
            )
            total_latency_ms += response.latency_ms
        except Exception as exc:  # noqa: BLE001 — isolate any provider/network failure to fallback
            logger.warning("l2_provider_error attempt=%d err=%s", attempt + 1, type(exc).__name__)
            return _run_fallback(
                ingest_result.source_text,
                reason=f"provider_error:{type(exc).__name__}",
                model_id=model_id,
                llm_calls=llm_calls,
            )

        try:
            parsed = parse_extraction_json(response.raw_text)
        except (ValueError, TypeError, ValidationError) as exc:
            last_error = format_validation_error(exc)
            logger.warning("l2_validation_error attempt=%d err=%s", attempt + 1, type(exc).__name__)
            user_prompt = (
                f"{base_user_prompt}\n\n"
                f"Your previous response was invalid ({last_error}). "
                "Return ONLY valid JSON matching the exact schema."
            )
            continue

        # Valid JSON matching schema: cache success before grounding.
        active_cache.put(
            key=cache_key,
            raw_response=response.raw_text,
            parsed_json=parsed.model_dump(),
            model_id=response.model_id,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_ms=total_latency_ms,
        )
        validated = ground_extraction(parsed, ingest_result.source_text)
        logger.info(
            "l2_ok model=%s calls=%d latency_ms=%.1f ungrounded=%d total=%d",
            model_id,
            llm_calls,
            total_latency_ms,
            validated.ungrounded_count,
            validated.total_items,
        )
        return ExtractionResult(
            extraction=validated.extraction,
            status=validated.status,
            source="llm",
            evidence=validated.evidence,
            flags=validated.flags,
            stats={
                "ungrounded_count": validated.ungrounded_count,
                "total_items": validated.total_items,
                "cache_hit": False,
                "llm_calls": llm_calls,
                "latency_ms": total_latency_ms,
                "prompt_version": PROMPT_VERSION,
                "schema_version": SCHEMA_VERSION,
                "model_id": model_id,
            },
        )

    return _run_fallback(
        ingest_result.source_text,
        reason="validation_failed_twice",
        model_id=model_id,
        llm_calls=llm_calls,
    )
