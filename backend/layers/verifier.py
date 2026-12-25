"""L4 Verifier: deterministic Proof-of-Skill levels, implied evidence, and penalty flags."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from backend.config import ScoringConfig, load_scoring_config
from backend.layers.normalizer import NormalizationResult, Taxonomy, normalize_skill
from backend.schemas import Evidence, Extraction, Flag, SkillClaim

DEFAULT_REFERENCE_YEAR = 2026
DEFAULT_REFERENCE_MONTH = 12

_ACTION_VERB_RE = re.compile(
    r"\b(?:architected|automated|built|configured|created|delivered|deployed|"
    r"designed|developed|engineered|implemented|improved|integrated|launched|"
    r"led|maintained|migrated|monitored|optimized|orchestrated|reduced|"
    r"refactored|scaled|shipped|streamlined|tested|trained|wrote)\b",
    re.IGNORECASE,
)

_QUANTIFIED_OUTCOME_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?[xX]\b|\$\s*\d+|\b\d+[kKmMbB]\+?\b|"
    r"\b\d+\s*(?:ms|s|sec|seconds|minutes|hours|days|users|requests|rps|qps|reqs|clients|nodes|tb|gb)\b)",
    re.IGNORECASE,
)

_YEARS_CLAIM_RE = re.compile(
    r"(?P<years>\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience\s+(?:in|with)\s+)?(?P<skill>[A-Za-z0-9.+#/-]+)"
    r"|(?P<skill2>[A-Za-z0-9.+#/-]+)\s*\(\s*(?P<years2>\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*\)",
    re.IGNORECASE,
)

_MONTH_NAMES = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


class VerificationResult(BaseModel):
    """Output contract of L4 Verifier."""

    skills: list[SkillClaim] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    stats: dict[str, int | float] = Field(default_factory=dict)


@dataclass
class _DirectHit:
    level: int
    entry_key: str
    section: str
    evidence: Evidence


def parse_year_month(
    raw: str | None,
    *,
    ref_year: int = DEFAULT_REFERENCE_YEAR,
    ref_month: int = DEFAULT_REFERENCE_MONTH,
) -> tuple[int, int] | None:
    """Parse YYYY-MM, YYYY, Mon YYYY, or present/current into (year, month)."""
    if not raw:
        return None
    s = raw.strip().lower()
    if s in {"present", "current", "now"}:
        return (ref_year, ref_month)
    m = re.match(r"^(\d{4})[-/](\d{1,2})$", s)
    if m:
        return (int(m.group(1)), max(1, min(12, int(m.group(2)))))
    m_year = re.match(r"^(\d{4})$", s)
    if m_year:
        return (int(m_year.group(1)), 6)
    m_mon = re.match(r"^([a-z]+)\s+(\d{4})$", s)
    if m_mon and m_mon.group(1) in _MONTH_NAMES:
        return (int(m_mon.group(2)), _MONTH_NAMES[m_mon.group(1)])
    return None


def months_between(
    start: str | None,
    end: str | None,
    *,
    ref_year: int = DEFAULT_REFERENCE_YEAR,
    ref_month: int = DEFAULT_REFERENCE_MONTH,
) -> float:
    """Compute non-negative duration in months between two date strings."""
    s_ym = parse_year_month(start, ref_year=ref_year, ref_month=ref_month)
    e_ym = parse_year_month(end or "present", ref_year=ref_year, ref_month=ref_month)
    if s_ym is None or e_ym is None:
        return 0.0
    diff = (e_ym[0] - s_ym[0]) * 12 + (e_ym[1] - s_ym[1])
    return float(max(0, diff))


def _make_evidence(section: str, quote: str, source_text: str) -> Evidence:
    idx = source_text.find(quote) if quote else -1
    if idx != -1:
        return Evidence(section=section, start=idx, end=idx + len(quote), text=quote)
    return Evidence(section=section, start=0, end=0, text=quote)


def _extract_years_claimed(
    source_text: str, taxonomy: Taxonomy
) -> dict[str, tuple[float, Evidence]]:
    """Extract explicit 'X years of Skill' claims mapped to canonical_id."""
    claimed: dict[str, tuple[float, Evidence]] = {}
    for m in _YEARS_CLAIM_RE.finditer(source_text):
        yrs_raw = m.group("years") or m.group("years2")
        skill_raw = m.group("skill") or m.group("skill2")
        if not yrs_raw or not skill_raw:
            continue
        yrs = float(yrs_raw)
        norm = normalize_skill(skill_raw, context=m.group(0), taxonomy=taxonomy)
        if norm.canonical_id is not None:
            ev = Evidence(section="body", start=m.start(), end=m.end(), text=m.group(0))
            prev = claimed.get(norm.canonical_id)
            if prev is None or yrs > prev[0]:
                claimed[norm.canonical_id] = (yrs, ev)
    return claimed


def _scan_quote_for_skills(
    quote: str, taxonomy: Taxonomy
) -> list[str]:
    """Fallback scan of a bullet quote for taxonomy skills when bullet.tools is empty."""
    q_lower = quote.lower()
    found: list[str] = []
    for entry in taxonomy.entries:
        terms = [entry.label, *entry.aliases]
        for term in terms:
            t = term.strip().lower()
            if len(t) < 2:
                continue
            if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", q_lower):
                norm = normalize_skill(term, context=quote, taxonomy=taxonomy)
                if norm.canonical_id == entry.id:
                    found.append(entry.id)
                    break
    return found


def verify_claims(
    extraction: Extraction,
    normalization: NormalizationResult,
    source_text: str,
    *,
    taxonomy: Taxonomy | None = None,
    config: ScoringConfig | None = None,
    jd_skill_ids: set[str] | None = None,
    reference_year: int = DEFAULT_REFERENCE_YEAR,
    reference_month: int = DEFAULT_REFERENCE_MONTH,
) -> VerificationResult:
    """Compute deterministic Proof-of-Skill levels (0-3), implied evidence, and penalty flags.

    Input:
        extraction: Grounded Extraction from L2/L2v/L2f.
        normalization: L3 NormalizationResult.
        source_text: Sanitized source text from L0 for Evidence offsets.
        taxonomy: Optional preloaded Taxonomy.
        config: Optional ScoringConfig (defaults to config/scoring.yaml).
        jd_skill_ids: Optional set of JD canonical skill IDs for JD_MIRRORING check.
        reference_year/month: Deterministic reference date for 'present' roles.

    Output:
        VerificationResult with `SkillClaim`s, itemized `Flag`s with `Evidence`,
        and summary `stats`.

    Failure behavior:
        Purely deterministic; never calls an LLM or reads external state beyond
        default config/taxonomy if omitted.
    """
    tax = taxonomy or Taxonomy.from_json()
    cfg = config or load_scoring_config()
    has_public_link = bool(extraction.links or extraction.open_source)

    # Index L3 normalized skills by section for fast lookup.
    skills_by_section: dict[str, list[tuple[str, str, float]]] = {}
    listed_claims: dict[str, tuple[str, str, float]] = {}  # cid -> (raw, quote, conf)
    for item in normalization.skills:
        if item.canonical_id is None:
            continue
        skills_by_section.setdefault(item.section, []).append(
            (item.canonical_id, item.raw, item.confidence)
        )
        if item.section == "skills":
            listed_claims.setdefault(
                item.canonical_id, (item.raw, item.quote, item.confidence)
            )

    direct_hits: dict[str, list[_DirectHit]] = {}
    total_bullets = 0
    vague_bullets = 0
    vague_evidence: list[Evidence] = []

    def _add_hit(cid: str, level: int, entry_key: str, section: str, quote: str) -> None:
        ev = _make_evidence(section, quote, source_text)
        direct_hits.setdefault(cid, []).append(
            _DirectHit(level=level, entry_key=entry_key, section=section, evidence=ev)
        )

    # 1. Inspect roles and their bullets.
    role_spans: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    for r_idx, role in enumerate(extraction.roles):
        sec = f"experience[{r_idx}]"
        entry_key = f"role:{r_idx}"
        dur_months = months_between(
            role.start, role.end, ref_year=reference_year, ref_month=reference_month
        )
        if role.employment_type == "full_time":
            s_ym = parse_year_month(role.start, ref_year=reference_year, ref_month=reference_month)
            e_ym = parse_year_month(
                role.end or "present", ref_year=reference_year, ref_month=reference_month
            )
            if s_ym and e_ym and e_ym >= s_ym:
                role_spans.append((s_ym, e_ym, role.header_quote))

        for b_idx, bullet in enumerate(role.bullets):
            total_bullets += 1
            b_sec = f"{sec}.bullets[{b_idx}].tools"
            tool_entries = skills_by_section.get(b_sec, [])
            cids = [cid for cid, _raw, _conf in tool_entries]
            if not cids:
                cids = _scan_quote_for_skills(bullet.quote, tax)

            has_action = bool(_ACTION_VERB_RE.search(bullet.quote))
            has_outcome = bool(_QUANTIFIED_OUTCOME_RE.search(bullet.quote))
            if not cids and not has_outcome:
                vague_bullets += 1
                if len(vague_evidence) < 3:
                    vague_evidence.append(_make_evidence(sec, bullet.quote, source_text))

            for cid in set(cids):
                if has_action:
                    level = 3 if (has_outcome or dur_months >= 6.0 or has_public_link) else 2
                else:
                    level = 1
                _add_hit(cid, level, entry_key, sec, bullet.quote)

    # 2. Inspect projects and their bullets.
    for p_idx, proj in enumerate(extraction.projects):
        sec = f"projects[{p_idx}]"
        entry_key = f"proj:{p_idx}"
        stack_sec = f"{sec}.tech_stack"
        for cid, _raw, _conf in skills_by_section.get(stack_sec, []):
            _add_hit(cid, 1, entry_key, sec, proj.header_quote)

        for b_idx, bullet in enumerate(proj.bullets):
            total_bullets += 1
            b_sec = f"{sec}.bullets[{b_idx}].tools"
            tool_entries = skills_by_section.get(b_sec, [])
            cids = [cid for cid, _raw, _conf in tool_entries]
            if not cids:
                cids = _scan_quote_for_skills(bullet.quote, tax)

            has_action = bool(_ACTION_VERB_RE.search(bullet.quote))
            has_outcome = bool(_QUANTIFIED_OUTCOME_RE.search(bullet.quote))
            if not cids and not has_outcome:
                vague_bullets += 1
                if len(vague_evidence) < 3:
                    vague_evidence.append(_make_evidence(sec, bullet.quote, source_text))

            for cid in set(cids):
                if has_action:
                    level = 3 if (has_outcome or has_public_link) else 2
                else:
                    level = 1
                _add_hit(cid, level, entry_key, sec, bullet.quote)

    # 3. Inspect certifications (counts as level 1 external mention if skill named).
    for c_idx, cert in enumerate(extraction.certifications):
        for cid in _scan_quote_for_skills(cert.name, tax):
            _add_hit(cid, 1, f"cert:{c_idx}", "certifications", cert.quote)

    # 4. Build direct SkillClaims (corroboration in >= 2 distinct entries promotes to 3).
    all_cids = set(listed_claims.keys()) | set(direct_hits.keys())
    direct_levels: dict[str, int] = {}
    direct_evidence: dict[str, list[Evidence]] = {}
    years_claimed_map = _extract_years_claimed(source_text, tax)

    for cid in sorted(all_cids):
        hits = direct_hits.get(cid, [])
        if not hits:
            direct_levels[cid] = 0
            if cid in listed_claims:
                _raw, quote, _conf = listed_claims[cid]
                direct_evidence[cid] = [_make_evidence("skills", quote, source_text)]
            else:
                direct_evidence[cid] = []
        else:
            distinct_entries = {h.entry_key for h in hits}
            max_lvl = max(h.level for h in hits)
            if len(distinct_entries) >= 2 and max_lvl >= 1:
                max_lvl = 3
            direct_levels[cid] = max_lvl
            direct_evidence[cid] = [h.evidence for h in hits]

    # 5. Propagate implied evidence to taxonomy parents (capped at level 2).
    implied_levels: dict[str, int] = {}
    implied_evidence: dict[str, list[Evidence]] = {}
    for cid, lvl in direct_levels.items():
        if lvl <= 0:
            continue
        implied_lvl = min(2, lvl)
        for parent_id in tax.parents_of(cid):
            if implied_lvl > implied_levels.get(parent_id, 0):
                implied_levels[parent_id] = implied_lvl
                implied_evidence[parent_id] = list(direct_evidence.get(cid, []))[:2]

    final_cids = sorted(set(direct_levels.keys()) | set(implied_levels.keys()))
    claims: list[SkillClaim] = []
    for cid in final_cids:
        d_lvl = direct_levels.get(cid, 0)
        i_lvl = implied_levels.get(cid, 0)
        use_implied = i_lvl > d_lvl
        proof_level = i_lvl if use_implied else d_lvl
        ev_list = implied_evidence.get(cid, []) if use_implied else direct_evidence.get(cid, [])

        claimed_in: list[str] = []
        if cid in listed_claims:
            claimed_in.append("skills")
        for h in direct_hits.get(cid, []):
            if h.section not in claimed_in:
                claimed_in.append(h.section)
        if use_implied and "implied_from_child" not in claimed_in:
            claimed_in.append("implied_from_child")

        raw_name = (
            listed_claims[cid][0]
            if cid in listed_claims
            else (tax.get(cid).label if tax.get(cid) else cid)
        )
        conf = listed_claims[cid][2] if cid in listed_claims else 1.0
        yrs = years_claimed_map[cid][0] if cid in years_claimed_map else None

        claims.append(
            SkillClaim(
                raw=raw_name,
                canonical_id=cid,
                claimed_in=claimed_in,
                proof_level=proof_level,
                evidence=ev_list,
                implied=use_implied,
                years_claimed=yrs,
                confidence=conf,
            )
        )

    # 6. Compute deterministic penalty and info flags.
    flags: list[Flag] = []
    claim_by_id = {c.canonical_id: c for c in claims if c.canonical_id}

    listed_cids = list(listed_claims.keys())
    unsupported_listed = [
        cid for cid in listed_cids if claim_by_id[cid].proof_level == 0
    ]
    if len(listed_cids) >= cfg.penalties.filler_heavy.min_listed_skills:
        ratio = len(unsupported_listed) / len(listed_cids)
        if ratio > cfg.penalties.filler_heavy.unsupported_ratio_threshold:
            pts = min(
                cfg.penalties.filler_heavy.max_points,
                cfg.penalties.filler_heavy.scale
                * (ratio - cfg.penalties.filler_heavy.unsupported_ratio_threshold),
            )
            ev_items = [
                _make_evidence("skills", listed_claims[cid][1], source_text)
                for cid in unsupported_listed[:3]
            ]
            flags.append(
                Flag(
                    id="FILLER_HEAVY",
                    severity="penalty",
                    points=round(pts, 2),
                    message=(
                        f"{len(unsupported_listed)} of {len(listed_cids)} listed skills "
                        "have no supporting evidence outside the skills section."
                    ),
                    evidence=ev_items,
                )
            )

    if len(listed_cids) >= 20 and len(extraction.roles) <= 1:
        flags.append(
            Flag(
                id="SKILLS_DENSITY",
                severity="info",
                points=0.0,
                message=f"High skills density: {len(listed_cids)} listed skills across {len(extraction.roles)} role(s).",
            )
        )

    if jd_skill_ids and len(jd_skill_ids) >= 4:
        copied = [cid for cid in listed_cids if cid in jd_skill_ids]
        if len(copied) / len(jd_skill_ids) >= 0.50:
            copied_unsupported = [
                cid for cid in copied if claim_by_id[cid].proof_level == 0
            ]
            unsup_ratio = len(copied_unsupported) / len(copied)
            if unsup_ratio > 0.50:
                pts = min(
                    cfg.penalties.jd_mirroring.max_points,
                    round(cfg.penalties.jd_mirroring.max_points * unsup_ratio, 2),
                )
                flags.append(
                    Flag(
                        id="JD_MIRRORING",
                        severity="penalty",
                        points=pts,
                        message=(
                            f"Skills list copies {len(copied)}/{len(jd_skill_ids)} JD terms "
                            f"with {len(copied_unsupported)} unsupported."
                        ),
                        evidence=[
                            _make_evidence("skills", listed_claims[cid][1], source_text)
                            for cid in copied_unsupported[:3]
                        ],
                    )
                )

    # IMPOSSIBLE_TENURE and TECH_TIMELINE
    total_career_months = sum(
        months_between(r.start, r.end, ref_year=reference_year, ref_month=reference_month)
        for r in extraction.roles
    )
    if years_claimed_map and total_career_months > 0:
        max_possible_years = (total_career_months / 12.0) + 0.5
        impossible_hits = [
            (cid, yrs, ev)
            for cid, (yrs, ev) in years_claimed_map.items()
            if yrs > max_possible_years
        ]
        if impossible_hits:
            pts = min(
                cfg.penalties.impossible_tenure.max_points,
                len(impossible_hits) * cfg.penalties.impossible_tenure.points_per_skill,
            )
            flags.append(
                Flag(
                    id="IMPOSSIBLE_TENURE",
                    severity="penalty",
                    points=round(pts, 2),
                    message=(
                        f"Claimed years for {', '.join(c for c, _, _ in impossible_hits)} "
                        f"exceed total role tenure ({total_career_months / 12.0:.1f}y)."
                    ),
                    evidence=[ev for _, _, ev in impossible_hits[:3]],
                )
            )

    if years_claimed_map:
        timeline_hits: list[tuple[str, float, int, Evidence]] = []
        for cid, (yrs, ev) in years_claimed_map.items():
            entry = tax.get(cid)
            if entry and entry.first_release_year:
                max_age = (reference_year - entry.first_release_year) + 1
                if yrs > max_age:
                    timeline_hits.append((cid, yrs, entry.first_release_year, ev))
        if timeline_hits:
            pts = min(
                cfg.penalties.tech_timeline.max_points,
                len(timeline_hits) * cfg.penalties.tech_timeline.points_per_skill,
            )
            flags.append(
                Flag(
                    id="TECH_TIMELINE",
                    severity="penalty",
                    points=round(pts, 2),
                    message=(
                        "Claimed years exceed technology existence: "
                        + ", ".join(
                            f"{cid} ({yrs:g}y > since {ry})"
                            for cid, yrs, ry, _ in timeline_hits
                        )
                    ),
                    evidence=[ev for _, _, _, ev in timeline_hits[:3]],
                )
            )

    # OVERLAPPING_FT_ROLES
    overlap_count = 0
    overlap_evidence: list[Evidence] = []
    for i in range(len(role_spans)):
        s1, e1, q1 = role_spans[i]
        for j in range(i + 1, len(role_spans)):
            s2, e2, q2 = role_spans[j]
            start_m = max(s1[0] * 12 + s1[1], s2[0] * 12 + s2[1])
            end_m = min(e1[0] * 12 + e1[1], e2[0] * 12 + e2[1])
            if (end_m - start_m) > cfg.penalties.overlapping_ft_roles.min_overlap_months:
                overlap_count += 1
                if len(overlap_evidence) < 2:
                    overlap_evidence.append(_make_evidence("experience", q1, source_text))
                    overlap_evidence.append(_make_evidence("experience", q2, source_text))
    if overlap_count > 0:
        pts = min(
            cfg.penalties.overlapping_ft_roles.max_points,
            overlap_count * cfg.penalties.overlapping_ft_roles.points_per_overlap,
        )
        flags.append(
            Flag(
                id="OVERLAPPING_FT_ROLES",
                severity="penalty",
                points=round(pts, 2),
                message=f"Detected {overlap_count} overlapping full-time role pair(s) (>3 months).",
                evidence=overlap_evidence,
            )
        )

    # VAGUE_BULLETS
    if total_bullets > 0:
        vague_ratio = vague_bullets / total_bullets
        if vague_ratio > cfg.penalties.vague_bullets.ratio_threshold:
            flags.append(
                Flag(
                    id="VAGUE_BULLETS",
                    severity="penalty",
                    points=round(cfg.penalties.vague_bullets.max_points, 2),
                    message=(
                        f"{vague_bullets} of {total_bullets} bullets lack both "
                        "named tools and quantified outcomes."
                    ),
                    evidence=vague_evidence,
                )
            )

    return VerificationResult(
        skills=claims,
        flags=flags,
        stats={
            "listed_skills": len(listed_cids),
            "unsupported_listed": len(unsupported_listed),
            "bullets": total_bullets,
            "vague_bullets": vague_bullets,
            "total_months": round(total_career_months, 1),
        },
    )
