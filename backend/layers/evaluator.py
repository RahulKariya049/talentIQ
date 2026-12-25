"""L7 Final Evaluator: pure deterministic scoring function (no I/O, no clock, no LLM)."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from backend.config import ScoringConfig
from backend.layers.jd_analyzer import JDAnalysis, JDRequirement
from backend.layers.normalizer import Taxonomy
from backend.layers.verifier import (
    DEFAULT_REFERENCE_MONTH,
    DEFAULT_REFERENCE_YEAR,
    parse_year_month,
)
from backend.schemas import CandidateFeatures, Evidence, RoleEntry, SkillClaim


class ScoreItem(BaseModel):
    """Single additive contribution or penalty in the final score breakdown."""

    component: str
    points: float
    reason: str
    evidence: list[Evidence] = Field(default_factory=list)


class RequirementCoverage(BaseModel):
    """Per-JD-requirement best matching candidate skill and coverage."""

    requirement: str
    canonical_id: str | None = None
    importance: str
    coverage: float
    matched_skill: str | None = None
    proof_level: int | None = None


class GapItem(BaseModel):
    """Low-coverage requirement with taxonomy-derived upskilling suggestion."""

    requirement: str
    canonical_id: str | None = None
    coverage: float
    suggestion: str


class ScoreResult(BaseModel):
    """Deterministic L7 evaluation output; sum(item.points) == final_score."""

    candidate_id: str
    final_score: float
    tier: Literal["Strong", "Possible", "Weak"]
    skill_fit: float
    experience_score: float
    oss_score: float
    raw_score: float
    penalties_applied: float
    must_have_capped: bool = False
    items: list[ScoreItem] = Field(default_factory=list)
    requirement_coverage: list[RequirementCoverage] = Field(default_factory=list)
    gaps: list[GapItem] = Field(default_factory=list)


def _skill_match(
    req_id: str | None,
    claim_id: str | None,
    taxonomy: Taxonomy,
    config: ScoringConfig,
    sibling_sims: dict[tuple[str, str], float] | None,
) -> float:
    if not req_id or not claim_id:
        return 0.0
    if req_id == claim_id:
        return config.skill_match.exact
    if req_id in taxonomy.parents_of(claim_id):
        return config.skill_match.child_of_req
    if claim_id in taxonomy.parents_of(req_id):
        return config.skill_match.parent_of_req
    if claim_id in taxonomy.siblings_of(req_id) and sibling_sims:
        sim = sibling_sims.get((req_id, claim_id)) or sibling_sims.get((claim_id, req_id)) or 0.0
        if sim >= config.skill_match.sibling_sim_threshold:
            return config.skill_match.sibling_weight * sim
    return 0.0


def _role_relevance(
    role: RoleEntry,
    jd: JDAnalysis,
    required_ids: set[str],
) -> float:
    title_sim = 0.0
    if jd.title and role.title:
        title_sim = fuzz.token_set_ratio(jd.title.lower(), role.title.lower()) / 100.0
    skill_share = 0.0
    if required_ids:
        matched = len(required_ids & set(role.evidenced_skill_ids))
        skill_share = matched / len(required_ids)
    return max(title_sim, skill_share)


def _years_since_role_end(
    role: RoleEntry,
    idx: int,
    features: CandidateFeatures,
    reference_year: int,
    reference_month: int,
) -> float:
    precomputed = features.stats.get("role_years_since_end")
    if isinstance(precomputed, list) and idx < len(precomputed):
        return float(precomputed[idx])
    end_ym = parse_year_month(
        role.end or "present", ref_year=reference_year, ref_month=reference_month
    )
    if end_ym is None:
        return 0.0
    months_ago = max(0, (reference_year - end_ym[0]) * 12 + (reference_month - end_ym[1]))
    return months_ago / 12.0


def _gap_suggestion(req: JDRequirement, taxonomy: Taxonomy) -> str:
    if not req.canonical_id:
        return f"Build and document a concrete project using {req.label}."
    children = taxonomy.children_of(req.canonical_id)
    parents = taxonomy.parents_of(req.canonical_id)
    related = [
        taxonomy.get(rid).label for rid in [*children[:2], *parents[:1]] if taxonomy.get(rid)
    ]
    if related:
        return f"Demonstrate {req.label} in a project bullet (related: {', '.join(related)})."
    return f"Demonstrate {req.label} in a role or project bullet with measurable impact."


def score(
    features: CandidateFeatures,
    jd: JDAnalysis,
    config: ScoringConfig,
    *,
    taxonomy: Taxonomy | None = None,
    sibling_sims: dict[tuple[str, str], float] | None = None,
    reference_year: int = DEFAULT_REFERENCE_YEAR,
    reference_month: int = DEFAULT_REFERENCE_MONTH,
) -> ScoreResult:
    """Pure deterministic evaluator: CandidateFeatures + JDAnalysis + ScoringConfig -> ScoreResult.

    Never reads files, DB, network, or the system clock.
    Guarantees `round(sum(item.points for item in result.items), 2) == result.final_score`.
    """
    tax = taxonomy or Taxonomy([])

    # 1. SkillFit
    active_reqs = [r for r in jd.requirements if r.importance != "ignore"]
    required_ids = {
        r.canonical_id
        for r in active_reqs
        if r.canonical_id and r.importance in {"required", "must_have"}
    }

    weighted_cov_sum = 0.0
    weight_sum = 0.0
    req_coverages: list[RequirementCoverage] = []
    gaps: list[GapItem] = []
    skill_evidence: list[Evidence] = []
    must_have_failed = False

    for req in active_reqs:
        w = (
            config.requirement_weights.preferred
            if req.importance == "preferred"
            else config.requirement_weights.required
        )
        best_cov = 0.0
        best_claim: SkillClaim | None = None

        for claim in features.skills:
            m = _skill_match(req.canonical_id, claim.canonical_id, tax, config, sibling_sims)
            if m <= 0.0:
                continue
            p_mult = config.proof_mult.get(claim.proof_level, 0.15)
            eff = claim.confidence * p_mult
            cov = min(1.0, m * eff)
            if cov > best_cov:
                best_cov = cov
                best_claim = claim

        weighted_cov_sum += w * best_cov
        weight_sum += w

        if req.importance == "must_have" and best_cov < config.must_have_gate.min_coverage:
            must_have_failed = True

        if best_claim and best_claim.evidence and len(skill_evidence) < 5:
            skill_evidence.append(best_claim.evidence[0])

        req_coverages.append(
            RequirementCoverage(
                requirement=req.label,
                canonical_id=req.canonical_id,
                importance=req.importance,
                coverage=round(best_cov, 4),
                matched_skill=best_claim.raw if best_claim else None,
                proof_level=best_claim.proof_level if best_claim else None,
            )
        )
        if best_cov < 0.50:
            gaps.append(
                GapItem(
                    requirement=req.label,
                    canonical_id=req.canonical_id,
                    coverage=round(best_cov, 4),
                    suggestion=_gap_suggestion(req, tax),
                )
            )

    skill_fit = (weighted_cov_sum / weight_sum) if weight_sum > 0 else 0.0

    # 2. ExperienceScore
    total_role_contrib = 0.0
    for idx, role in enumerate(features.roles):
        type_w = config.experience.type_weights.get(role.employment_type, 0.6)
        tier_w = config.experience.tier_weights.get(role.company_tier, 0.6)
        rel = _role_relevance(role, jd, required_ids)
        yrs_ago = _years_since_role_end(
            role, idx, features, reference_year, reference_month
        )
        recency = 0.5 ** (yrs_ago / max(0.1, config.experience.recency_half_life_years))
        total_role_contrib += role.months * type_w * tier_w * rel * recency

    exp_score = 1.0 - math.exp(-total_role_contrib / max(0.1, config.experience.k_exp))

    # 3. OSS
    oss_weight_sum = sum(sig.weight for sig in features.oss)
    all_unverified = bool(features.oss) and not any(sig.verified for sig in features.oss)
    oss_mult = config.oss.unverified_mult if all_unverified else 1.0
    oss_score = (
        (1.0 - math.exp(-oss_weight_sum / max(0.1, config.oss.k_oss))) * oss_mult
        if features.oss
        else 0.0
    )
    oss_evidence = [sig.evidence[0] for sig in features.oss if sig.evidence][:3]

    # 4. Raw score, penalties, must-have gate, and exact additive breakdown
    skill_pts = round(100.0 * config.weights.skill_fit * skill_fit, 2)
    exp_pts = round(100.0 * config.weights.experience * exp_score, 2)
    oss_pts = round(100.0 * config.weights.oss * oss_score, 2)
    raw_score = round(
        100.0
        * (
            config.weights.skill_fit * skill_fit
            + config.weights.experience * exp_score
            + config.weights.oss * oss_score
        ),
        2,
    )

    items: list[ScoreItem] = [
        ScoreItem(
            component="skill_fit",
            points=skill_pts,
            reason=f"Skill fit {skill_fit * 100:.1f}% across {len(active_reqs)} requirement(s).",
            evidence=skill_evidence,
        ),
        ScoreItem(
            component="experience",
            points=exp_pts,
            reason=f"Experience score {exp_score * 100:.1f}% across {len(features.roles)} role(s).",
        ),
        ScoreItem(
            component="oss",
            points=oss_pts,
            reason=f"Open-source score {oss_score * 100:.1f}% across {len(features.oss)} signal(s).",
            evidence=oss_evidence,
        ),
    ]

    penalty_flags = [f for f in features.flags if f.severity == "penalty" and f.points > 0]
    remaining_cap = config.penalties.max_total
    penalties_applied = 0.0
    for pflag in penalty_flags:
        if remaining_cap <= 0:
            break
        applied = round(min(pflag.points, remaining_cap), 2)
        if applied <= 0:
            continue
        remaining_cap -= applied
        penalties_applied = round(penalties_applied + applied, 2)
        items.append(
            ScoreItem(
                component=f"penalty:{pflag.id}",
                points=-applied,
                reason=pflag.message,
                evidence=list(pflag.evidence),
            )
        )

    final_score = max(0.0, min(100.0, round(raw_score - penalties_applied, 2)))
    if must_have_failed and final_score > config.must_have_gate.cap_score:
        final_score = round(config.must_have_gate.cap_score, 2)

    item_sum = round(sum(i.points for i in items), 2)
    diff = round(final_score - item_sum, 2)
    if diff != 0.0:
        reason = (
            f"Must-have gate cap ({config.must_have_gate.cap_score:g})"
            if must_have_failed
            else "Clamp / rounding adjustment"
        )
        items.append(
            ScoreItem(
                component="adjustment",
                points=diff,
                reason=reason,
            )
        )

    if final_score >= config.tiers.strong:
        tier: Literal["Strong", "Possible", "Weak"] = "Strong"
    elif final_score >= config.tiers.possible:
        tier = "Possible"
    else:
        tier = "Weak"

    return ScoreResult(
        candidate_id=features.candidate_id,
        final_score=final_score,
        tier=tier,
        skill_fit=round(skill_fit, 4),
        experience_score=round(exp_score, 4),
        oss_score=round(oss_score, 4),
        raw_score=raw_score,
        penalties_applied=penalties_applied,
        must_have_capped=must_have_failed,
        items=items,
        requirement_coverage=req_coverages,
        gaps=gaps,
    )
