"""L1 Integrity Gate: deterministic hidden-text and ATS-manipulation detection."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from talentiq.layers.ingest import IngestResult
from talentiq.schemas import Evidence, Flag

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATTERNS_PATH = REPO_ROOT / "data" / "integrity_patterns.yaml"
DEFAULT_TAXONOMY_PATH = REPO_ROOT / "data" / "taxonomy.json"


class GateResult(BaseModel):
    """Output contract of L1 Integrity Gate."""

    status: Literal["ok", "blocked"]
    flags: list[Flag] = Field(default_factory=list)


def _load_patterns(patterns_path: Path) -> tuple[list[re.Pattern[str]], list[re.Pattern[str]], int]:
    """Load and compile integrity regex patterns from YAML."""
    raw = yaml.safe_load(patterns_path.read_text(encoding="utf-8")) or {}
    inst = [re.compile(p, re.IGNORECASE) for p in raw.get("instruction_patterns", [])]
    jd_kw = [re.compile(p, re.IGNORECASE) for p in raw.get("jd_keyword_block_patterns", [])]
    min_skills = int(raw.get("min_hidden_skills_for_block", 2))
    return inst, jd_kw, min_skills


def _load_skill_terms(taxonomy_path: Path) -> list[re.Pattern[str]]:
    """Load canonical skill names and aliases (>= 3 chars) as word-boundary regexes."""
    if not taxonomy_path.is_file():
        return []
    raw = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    canonical: dict[str, list[str]] = raw.get("canonical_skills", {})
    terms: set[str] = set()
    for name, aliases in canonical.items():
        if len(name.strip()) >= 3:
            terms.add(name.strip().lower())
        for alias in aliases:
            a = alias.strip().lower()
            if len(a) >= 3:
                terms.add(a)
    return [re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE) for term in sorted(terms)]


def _span_overlaps(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    """Return True if [start, end) overlaps any range in ranges."""
    return any(start < r_end and end > r_start for r_start, r_end in ranges)


def check_integrity(
    ingest_result: IngestResult,
    *,
    patterns_path: Path | None = None,
    taxonomy_path: Path | None = None,
) -> GateResult:
    """Inspect sanitized text and FormatSpans for ATS/AI manipulation.

    Input:
        ingest_result: Output of L0 `ingest_file`.
        patterns_path: Optional override path to `integrity_patterns.yaml`.
        taxonomy_path: Optional override path to `taxonomy.json`.

    Output:
        GateResult with `status` ("ok" or "blocked") and all L0+L1 `flags`.
        Critical flags (`HIDDEN_INSTRUCTION`, `HIDDEN_KEYWORDS`) block ranking
        and prevent L2 LLM extraction until overridden by the recruiter.

    Failure behavior:
        Raises `FileNotFoundError` / `yaml.YAMLError` if the patterns file is
        missing or invalid.
    """
    p_path = patterns_path or DEFAULT_PATTERNS_PATH
    t_path = taxonomy_path or DEFAULT_TAXONOMY_PATH

    instruction_res, jd_block_res, min_hidden_skills = _load_patterns(p_path)
    skill_res = _load_skill_terms(t_path)

    source_text = ingest_result.source_text
    flags: list[Flag] = list(ingest_result.flags)
    instruction_ranges: list[tuple[int, int]] = []

    hidden_ranges = [
        (s.start, s.end) for s in ingest_result.format_spans if s.hidden and s.end > s.start
    ]

    # 1. Check ALL text (visible or hidden) for prompt/ATS instructions.
    for regex in instruction_res:
        for match in regex.finditer(source_text):
            m_start, m_end = match.start(), match.end()
            if _span_overlaps(m_start, m_end, instruction_ranges):
                continue
            instruction_ranges.append((m_start, m_end))
            in_hidden = _span_overlaps(m_start, m_end, hidden_ranges)
            where = "hidden" if in_hidden else "visible"
            flags.append(
                Flag(
                    id="HIDDEN_INSTRUCTION",
                    severity="critical",
                    points=0.0,
                    message=f"Instruction-like text targeting an ATS/AI detected in {where} text.",
                    evidence=[
                        Evidence(
                            section="hidden_text" if in_hidden else "body",
                            start=m_start,
                            end=m_end,
                            text=source_text[m_start:m_end],
                        )
                    ],
                )
            )

    # 2. Check hidden spans for keyword stuffing or benign hidden layout artifacts.
    for span in ingest_result.format_spans:
        if not span.hidden or span.end <= span.start:
            continue
        if _span_overlaps(span.start, span.end, instruction_ranges):
            continue
        snippet = source_text[span.start : span.end]
        if not snippet.strip():
            continue

        matched_skills = [rx.pattern for rx in skill_res if rx.search(snippet)]
        matched_jd_block = any(rx.search(snippet) for rx in jd_block_res)
        reason_label = span.reason or "hidden"

        if len(matched_skills) >= min_hidden_skills or matched_jd_block:
            flags.append(
                Flag(
                    id="HIDDEN_KEYWORDS",
                    severity="critical",
                    points=0.0,
                    message=(
                        f"Hidden text ({reason_label}) contains skill keywords or "
                        "a JD-like keyword block."
                    ),
                    evidence=[
                        Evidence(
                            section="hidden_text",
                            start=span.start,
                            end=span.end,
                            text=snippet[:300],
                        )
                    ],
                )
            )
        else:
            flags.append(
                Flag(
                    id="HIDDEN_TEXT_BENIGN",
                    severity="warning",
                    points=0.0,
                    message=(
                        f"Hidden text ({reason_label}) found without instructions or "
                        "skill keyword blocks."
                    ),
                    evidence=[
                        Evidence(
                            section="hidden_text",
                            start=span.start,
                            end=span.end,
                            text=snippet[:300],
                        )
                    ],
                )
            )

    blocked = any(flag.severity == "critical" for flag in flags)
    return GateResult(status="blocked" if blocked else "ok", flags=flags)
