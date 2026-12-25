"""L2v Validator: strict JSON/schema validation and deterministic quote grounding."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

from backend.schemas import (
    Evidence,
    ExtractedBullet,
    ExtractedCert,
    ExtractedEducation,
    ExtractedOSS,
    ExtractedProject,
    ExtractedRole,
    ExtractedSkill,
    Extraction,
    Flag,
)

DEFAULT_GROUNDING_THRESHOLD = 95.0
MAX_UNGROUNDED_RATIO = 0.30

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ValidationResult(BaseModel):
    """Output of quote-grounding validation on an Extraction."""

    extraction: Extraction
    evidence: list[Evidence] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    ungrounded_count: int = 0
    total_items: int = 0
    status: Literal["ok", "degraded"] = "ok"


def strip_code_fences(raw_text: str) -> str:
    """Remove optional surrounding markdown code fences from an LLM response."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = _FENCE_RE.sub("", text).strip()
    return text


def parse_extraction_json(raw_text: str) -> Extraction:
    """Parse raw LLM output and validate it strictly against the Extraction schema.

    Raises:
        ValueError: On invalid JSON or non-object payload.
        ValidationError: On Pydantic schema mismatch.
    """
    cleaned = strip_code_fences(raw_text)
    if not cleaned:
        raise ValueError("Empty LLM response.")
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object, got {type(data).__name__}.")
    return Extraction.model_validate(data)


def format_validation_error(exc: Exception) -> str:
    """Produce a concise validation error string suitable for a single LLM retry."""
    if isinstance(exc, ValidationError):
        return f"Schema validation failed: {exc.error_count()} error(s): {exc.errors()[:5]}"
    return f"JSON parse error: {exc}"


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize unicode, whitespace, case, and line-break hyphens with index map."""
    norm_chars: list[str] = []
    index_map: list[int] = []
    n = len(text)
    i = 0
    prev_space = True  # trim leading whitespace

    while i < n:
        ch = text[i]
        # Skip line-break hyphenation like "dev-\neloper"
        if ch == "-" and i + 1 < n and text[i + 1] in "\r\n":
            i += 1
            while i < n and text[i].isspace():
                i += 1
            continue

        decomposed = unicodedata.normalize("NFKC", ch).lower()
        for dch in decomposed:
            if dch.isspace():
                if not prev_space:
                    norm_chars.append(" ")
                    index_map.append(i)
                    prev_space = True
            else:
                norm_chars.append(dch)
                index_map.append(i)
                prev_space = False
        i += 1

    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        index_map.pop()

    return "".join(norm_chars), index_map


def find_quote_in_source(
    quote: str,
    source_text: str,
    *,
    norm_source: str | None = None,
    source_map: list[int] | None = None,
    threshold: float = DEFAULT_GROUNDING_THRESHOLD,
) -> tuple[int, int] | None:
    """Locate quote in source_text (exact, normalized exact, or rapidfuzz >= threshold)."""
    if not quote or not quote.strip() or not source_text:
        return None

    # 1. Exact substring fast path.
    idx = source_text.find(quote)
    if idx != -1:
        return (idx, idx + len(quote))

    # 2. Normalized exact match.
    norm_q, _ = _normalize_with_map(quote)
    if not norm_q:
        return None
    if norm_source is None or source_map is None:
        norm_source, source_map = _normalize_with_map(source_text)
    if not norm_source:
        return None

    n_idx = norm_source.find(norm_q)
    if n_idx != -1:
        start = source_map[n_idx]
        end = source_map[n_idx + len(norm_q) - 1] + 1
        return (start, min(end, len(source_text)))

    # 3. Fuzzy partial ratio fallback (handles minor line-break/hyphen drift).
    alignment = fuzz.partial_ratio_alignment(norm_q, norm_source)
    if alignment is not None and alignment.score >= threshold and alignment.dest_end > alignment.dest_start:
        start = source_map[alignment.dest_start]
        end = source_map[alignment.dest_end - 1] + 1
        return (start, min(end, len(source_text)))

    return None


def ground_extraction(
    extraction: Extraction,
    source_text: str,
    *,
    threshold: float = DEFAULT_GROUNDING_THRESHOLD,
) -> ValidationResult:
    """Ground every quote in extraction against source_text and drop ungrounded items.

    Input:
        extraction: Schema-validated Extraction object.
        source_text: Sanitized source text from L0.
        threshold: Minimum rapidfuzz partial ratio (default 95.0).

    Output:
        ValidationResult with grounded Extraction, recomputed Evidence offsets,
        UNGROUNDED_CLAIM info flag (if any dropped), and status ("degraded" if
        >30% of extracted items were ungrounded).

    Failure behavior:
        Never raises on missing quotes; ungrounded items are dropped and counted.
    """
    norm_source, source_map = _normalize_with_map(source_text)
    evidence: list[Evidence] = []
    total_items = 0
    ungrounded_count = 0

    def _check(section: str, quote: str) -> bool:
        nonlocal total_items, ungrounded_count
        total_items += 1
        span = find_quote_in_source(
            quote,
            source_text,
            norm_source=norm_source,
            source_map=source_map,
            threshold=threshold,
        )
        if span is None:
            ungrounded_count += 1
            return False
        start, end = span
        evidence.append(
            Evidence(section=section, start=start, end=end, text=source_text[start:end])
        )
        return True

    grounded_skills: list[ExtractedSkill] = [
        s for s in extraction.skills_listed if _check("skills", s.quote)
    ]

    grounded_roles: list[ExtractedRole] = []
    for idx, role in enumerate(extraction.roles):
        sec = f"experience[{idx}]"
        if not _check(sec, role.header_quote):
            # Still count/drop bullets inside an ungrounded role so stats stay honest.
            ungrounded_count += len(role.bullets)
            total_items += len(role.bullets)
            continue
        bullets: list[ExtractedBullet] = [
            b for b in role.bullets if _check(sec, b.quote)
        ]
        grounded_roles.append(role.model_copy(update={"bullets": bullets}))

    grounded_projects: list[ExtractedProject] = []
    for idx, proj in enumerate(extraction.projects):
        sec = f"projects[{idx}]"
        if not _check(sec, proj.header_quote):
            ungrounded_count += len(proj.bullets)
            total_items += len(proj.bullets)
            continue
        bullets = [b for b in proj.bullets if _check(sec, b.quote)]
        grounded_projects.append(proj.model_copy(update={"bullets": bullets}))

    grounded_edu: list[ExtractedEducation] = [
        e for e in extraction.education if _check("education", e.quote)
    ]
    grounded_certs: list[ExtractedCert] = [
        c for c in extraction.certifications if _check("certifications", c.quote)
    ]
    grounded_oss: list[ExtractedOSS] = [
        o for o in extraction.open_source if _check("open_source", o.quote)
    ]

    flags: list[Flag] = []
    if ungrounded_count > 0:
        flags.append(
            Flag(
                id="UNGROUNDED_CLAIM",
                severity="info",
                points=0.0,
                message=(
                    f"Dropped {ungrounded_count} of {total_items} extracted item(s) "
                    "whose quote was not found in the resume text."
                ),
            )
        )

    status: Literal["ok", "degraded"] = (
        "degraded"
        if total_items > 0 and (ungrounded_count / total_items) > MAX_UNGROUNDED_RATIO
        else "ok"
    )

    grounded = Extraction(
        skills_listed=grounded_skills,
        roles=grounded_roles,
        projects=grounded_projects,
        education=grounded_edu,
        certifications=grounded_certs,
        open_source=grounded_oss,
        links=list(extraction.links),
    )

    return ValidationResult(
        extraction=grounded,
        evidence=evidence,
        flags=flags,
        ungrounded_count=ungrounded_count,
        total_items=total_items,
        status=status,
    )
