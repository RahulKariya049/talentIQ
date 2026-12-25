"""L6 JD Analyzer: deterministic extraction of required/preferred/must-have skills."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from backend.layers.normalizer import Taxonomy, normalize_skill

Importance = Literal["required", "preferred", "must_have", "ignore"]

_IMPORTANCE_RANK: dict[Importance, int] = {
    "ignore": 0,
    "preferred": 1,
    "required": 2,
    "must_have": 3,
}

_PREFERRED_CUE_RE = re.compile(
    r"\b(?:preferred|nice\s+to\s+have|bonus|plus|optional|desirable|good\s+to\s+have)\b",
    re.IGNORECASE,
)
_MUST_CUE_RE = re.compile(
    r"\b(?:must[- ]have|mandatory|essential|strictly\s+required)\b",
    re.IGNORECASE,
)
_REQUIRED_CUE_RE = re.compile(
    r"\b(?:required|requirements?|qualifications?|responsibilities|what\s+you\s+bring)\b",
    re.IGNORECASE,
)
_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE)
_SENIORITY_RE = re.compile(
    r"\b(intern|junior|mid[- ]level|senior|staff|lead|principal)\b", re.IGNORECASE
)


class JDRequirement(BaseModel):
    """Single normalized skill requirement extracted from a Job Description."""

    canonical_id: str | None = None
    raw: str
    label: str
    importance: Importance = "required"
    min_years: float | None = None


class JDAnalysis(BaseModel):
    """Structured output of L6 JD Analyzer (editable by recruiter before L7)."""

    title: str | None = None
    seniority: str | None = None
    min_years: float | None = None
    requirements: list[JDRequirement] = Field(default_factory=list)


def _detect_title(lines: list[str]) -> str | None:
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) <= 80 and not _REQUIRED_CUE_RE.search(stripped):
            return stripped
        return None
    return None


def analyze_jd(jd_text: str, *, taxonomy: Taxonomy | None = None) -> JDAnalysis:
    """Parse a job description deterministically into normalized requirements.

    Input:
        jd_text: Raw job description text.
        taxonomy: Optional preloaded Taxonomy (defaults to `data/taxonomy.json`).

    Output:
        JDAnalysis with optional title, seniority, min_years, and deduplicated
        `JDRequirement`s tagged `must_have`, `required`, or `preferred`.

    Failure behavior:
        Deterministic and offline; never calls an LLM.
    """
    tax = taxonomy or Taxonomy.from_json()
    lines = jd_text.splitlines()
    title = _detect_title(lines)

    sen_match = _SENIORITY_RE.search(jd_text)
    seniority = sen_match.group(1).lower() if sen_match else None

    yrs_matches = [float(m.group(1)) for m in _YEARS_RE.finditer(jd_text)]
    min_years = max(yrs_matches) if yrs_matches else None

    section_importance: Importance = "required"
    reqs_by_id: dict[str, JDRequirement] = {}

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        # Update section importance if line looks like a heading or contains strong cues.
        line_importance = section_importance
        if _PREFERRED_CUE_RE.search(line):
            line_importance = "preferred"
            if line.endswith(":") or len(line.split()) <= 5:
                section_importance = "preferred"
        elif _MUST_CUE_RE.search(line):
            line_importance = "must_have"
            if line.endswith(":") or len(line.split()) <= 5:
                section_importance = "must_have"
        elif _REQUIRED_CUE_RE.search(line):
            line_importance = "required"
            if line.endswith(":") or len(line.split()) <= 5:
                section_importance = "required"

        line_yrs_m = _YEARS_RE.search(line)
        line_yrs = float(line_yrs_m.group(1)) if line_yrs_m else None
        line_lower = line.lower()

        for entry in tax.entries:
            matched_term: str | None = None
            for term in [entry.label, *entry.aliases]:
                t = term.strip().lower()
                if not t:
                    continue
                if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", line_lower):
                    norm = normalize_skill(term, context=line, taxonomy=tax)
                    if norm.canonical_id == entry.id:
                        matched_term = term
                        break
            if matched_term is None:
                continue

            existing = reqs_by_id.get(entry.id)
            if existing is None:
                reqs_by_id[entry.id] = JDRequirement(
                    canonical_id=entry.id,
                    raw=matched_term,
                    label=entry.label,
                    importance=line_importance,
                    min_years=line_yrs,
                )
            else:
                if _IMPORTANCE_RANK[line_importance] > _IMPORTANCE_RANK[existing.importance]:
                    existing.importance = line_importance
                if line_yrs is not None and (
                    existing.min_years is None or line_yrs > existing.min_years
                ):
                    existing.min_years = line_yrs

    requirements = sorted(
        reqs_by_id.values(),
        key=lambda r: (-_IMPORTANCE_RANK[r.importance], r.label.lower()),
    )

    return JDAnalysis(
        title=title,
        seniority=seniority,
        min_years=min_years,
        requirements=requirements,
    )
