"""L5 Signals: company tier, open-source signals, tenure, and recency."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from backend.layers.normalizer import NormalizationResult
from backend.layers.verifier import (
    DEFAULT_REFERENCE_MONTH,
    DEFAULT_REFERENCE_YEAR,
    VerificationResult,
    months_between,
    parse_year_month,
)
from backend.schemas import (
    CandidateFeatures,
    Evidence,
    Extraction,
    Flag,
    OSSSignal,
    RoleEntry,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPANIES_PATH = REPO_ROOT / "data" / "companies.json"
DEFAULT_OSS_PATH = REPO_ROOT / "data" / "oss_projects.json"

CompanyTier = Literal["tier1", "tier2", "tier3", "unknown"]

_OSS_URL_RE = re.compile(r"https?://(?:www\.)?(?:github\.com|gitlab\.com)/[^\s]+", re.IGNORECASE)


def _load_company_tiers(path: Path | None = None) -> dict[str, CompanyTier]:
    c_path = path or DEFAULT_COMPANIES_PATH
    if not c_path.is_file():
        return {}
    raw = json.loads(c_path.read_text(encoding="utf-8"))
    mapping: dict[str, CompanyTier] = {}
    for item in raw.get("companies", []):
        tier_num = int(item.get("tier", 3))
        tier: CompanyTier = (
            "tier1" if tier_num == 1 else "tier2" if tier_num == 2 else "tier3"
        )
        for term in [item.get("name", ""), *item.get("aliases", [])]:
            key = term.strip().lower()
            if key:
                mapping[key] = tier
    return mapping


def _load_oss_catalog(path: Path | None = None) -> list[tuple[str, float]]:
    o_path = path or DEFAULT_OSS_PATH
    if not o_path.is_file():
        return []
    raw = json.loads(o_path.read_text(encoding="utf-8"))
    entries: list[tuple[str, float]] = []
    for item in raw.get("projects", []):
        weight = float(item.get("weight", 1.0))
        for term in [item.get("name", ""), *item.get("aliases", [])]:
            key = term.strip().lower()
            if key:
                entries.append((key, weight))
    return entries


def _resolve_company_tier(
    company: str | None, company_map: dict[str, CompanyTier]
) -> CompanyTier:
    if not company:
        return "unknown"
    cleaned = company.strip().lower()
    if cleaned in company_map:
        return company_map[cleaned]
    for alias, tier in company_map.items():
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", cleaned):
            return tier
    return "unknown"


def _match_oss_weight(text: str, oss_catalog: list[tuple[str, float]]) -> float:
    lowered = text.lower()
    best = 1.0
    for alias, weight in oss_catalog:
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lowered):
            best = max(best, weight)
    return best


def _find_evidence(section: str, quote: str, source_text: str) -> list[Evidence]:
    if not quote:
        return []
    idx = source_text.find(quote)
    if idx != -1:
        return [Evidence(section=section, start=idx, end=idx + len(quote), text=quote)]
    return [Evidence(section=section, start=0, end=0, text=quote)]


def build_candidate_features(
    candidate_id: str,
    extraction: Extraction,
    verification: VerificationResult,
    normalization: NormalizationResult,
    source_text: str,
    *,
    gate_flags: list[Flag] | None = None,
    extraction_flags: list[Flag] | None = None,
    extraction_stats: dict[str, Any] | None = None,
    status: Literal["ok", "degraded", "failed", "blocked"] = "ok",
    companies_path: Path | None = None,
    oss_path: Path | None = None,
    reference_year: int = DEFAULT_REFERENCE_YEAR,
    reference_month: int = DEFAULT_REFERENCE_MONTH,
) -> CandidateFeatures:
    """Build identity-blind CandidateFeatures from L1-L4 outputs and L5 lookup tables.

    Input:
        candidate_id: Opaque candidate identifier (no PII).
        extraction, verification, normalization, source_text: L2-L4 outputs.

    Output:
        Identity-blind `CandidateFeatures` ready for L7 Final Evaluator.
    """
    company_map = _load_company_tiers(companies_path)
    oss_catalog = _load_oss_catalog(oss_path)

    # Map role index -> evidenced canonical skill IDs from L3/L4.
    role_skills: dict[int, set[str]] = {}
    for item in normalization.skills:
        if item.canonical_id is None:
            continue
        m = re.match(r"^experience\[(\d+)\]", item.section)
        if m:
            role_skills.setdefault(int(m.group(1)), set()).add(item.canonical_id)
    for claim in verification.skills:
        if claim.canonical_id is None or claim.proof_level == 0:
            continue
        for sec in claim.claimed_in:
            m = re.match(r"^experience\[(\d+)\]", sec)
            if m:
                role_skills.setdefault(int(m.group(1)), set()).add(claim.canonical_id)

    roles: list[RoleEntry] = []
    role_years_since_end: list[float] = []
    for r_idx, role in enumerate(extraction.roles):
        months = months_between(
            role.start, role.end, ref_year=reference_year, ref_month=reference_month
        )
        end_ym = parse_year_month(
            role.end or "present", ref_year=reference_year, ref_month=reference_month
        )
        if end_ym is None:
            yrs_ago = 0.0
        else:
            months_ago = max(0, (reference_year - end_ym[0]) * 12 + (reference_month - end_ym[1]))
            yrs_ago = round(months_ago / 12.0, 4)
        role_years_since_end.append(yrs_ago)

        roles.append(
            RoleEntry(
                company=role.company,
                title=role.title,
                start=role.start,
                end=role.end,
                months=months,
                employment_type=role.employment_type,
                company_tier=_resolve_company_tier(role.company, company_map),
                evidenced_skill_ids=sorted(role_skills.get(r_idx, set())),
                bullets=list(role.bullets),
            )
        )

    oss_signals: list[OSSSignal] = []
    for item in extraction.open_source:
        combined = f"{item.project or ''} {item.claim} {item.quote}"
        weight = _match_oss_weight(combined, oss_catalog)
        oss_signals.append(
            OSSSignal(
                project=item.project,
                claim=item.claim,
                weight=weight,
                verified=False,
                evidence=_find_evidence("open_source", item.quote, source_text),
            )
        )

    if not oss_signals:
        for link in extraction.links:
            if _OSS_URL_RE.match(link):
                oss_signals.append(
                    OSSSignal(
                        project=None,
                        claim=f"Public code repository/profile link: {link}",
                        weight=0.8,
                        verified=False,
                        evidence=_find_evidence("links", link, source_text),
                    )
                )

    all_flags: list[Flag] = [
        *(gate_flags or []),
        *(extraction_flags or []),
        *verification.flags,
    ]
    stats: dict[str, Any] = {
        **(extraction_stats or {}),
        **verification.stats,
        "role_years_since_end": role_years_since_end,
    }

    return CandidateFeatures(
        candidate_id=candidate_id,
        skills=list(verification.skills),
        roles=roles,
        oss=oss_signals,
        flags=all_flags,
        stats=stats,
        status=status,
    )
