"""Typed Pydantic v2 contracts shared across TalentIQ v2 layers."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """Exact substring reference into the sanitized resume source text."""

    section: str
    start: int
    end: int
    text: str


class FormatSpan(BaseModel):
    """Formatting metadata span produced by L0 Ingest."""

    start: int
    end: int
    hidden: bool
    reason: str | None = None


class Flag(BaseModel):
    """Integrity, quality, or penalty flag attached to a candidate."""

    id: str
    severity: Literal["info", "warning", "penalty", "critical"]
    points: float = 0.0
    message: str
    evidence: list[Evidence] = Field(default_factory=list)


class ExtractedSkill(BaseModel):
    """Raw skill entry extracted from the resume's skills section."""

    text: str
    quote: str


class ExtractedBullet(BaseModel):
    """Verbatim bullet/sentence with tools named in that bullet."""

    quote: str
    tools: list[str] = Field(default_factory=list)


class ExtractedRole(BaseModel):
    """Work experience entry extracted by L2 (facts and verbatim quotes only)."""

    company: str | None = None
    title: str | None = None
    start: str | None = None
    end: str | None = None
    employment_type: Literal["full_time", "internship", "contract", "freelance", "unknown"] = (
        "unknown"
    )
    header_quote: str
    bullets: list[ExtractedBullet] = Field(default_factory=list)


class ExtractedProject(BaseModel):
    """Project entry extracted by L2."""

    name: str | None = None
    tech_stack: list[str] = Field(default_factory=list)
    header_quote: str
    bullets: list[ExtractedBullet] = Field(default_factory=list)


class ExtractedEducation(BaseModel):
    """Education entry extracted by L2."""

    institution: str | None = None
    degree: str | None = None
    field: str | None = None
    year: str | None = None
    quote: str


class ExtractedCert(BaseModel):
    """Certification entry extracted by L2."""

    name: str
    quote: str


class ExtractedOSS(BaseModel):
    """Open-source contribution claim extracted by L2."""

    project: str | None = None
    claim: str
    quote: str


class Extraction(BaseModel):
    """Strict L2 Extractor output schema (no scores, no judgments)."""

    skills_listed: list[ExtractedSkill] = Field(default_factory=list)
    roles: list[ExtractedRole] = Field(default_factory=list)
    projects: list[ExtractedProject] = Field(default_factory=list)
    education: list[ExtractedEducation] = Field(default_factory=list)
    certifications: list[ExtractedCert] = Field(default_factory=list)
    open_source: list[ExtractedOSS] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)


class SkillClaim(BaseModel):
    """Normalized and proof-verified skill claim produced by L3/L4."""

    raw: str
    canonical_id: str | None = None
    claimed_in: list[str] = Field(default_factory=list)
    proof_level: int = Field(ge=0, le=3)
    evidence: list[Evidence] = Field(default_factory=list)
    implied: bool = False
    years_claimed: float | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RoleEntry(BaseModel):
    """Normalized role with L5 signals (tenure, tier, evidenced skills)."""

    company: str | None = None
    title: str | None = None
    start: str | None = None
    end: str | None = None
    months: float = 0.0
    employment_type: Literal["full_time", "internship", "contract", "freelance", "unknown"] = (
        "unknown"
    )
    company_tier: Literal["tier1", "tier2", "tier3", "unknown"] = "unknown"
    evidenced_skill_ids: list[str] = Field(default_factory=list)
    bullets: list[ExtractedBullet] = Field(default_factory=list)


class OSSSignal(BaseModel):
    """Open-source signal produced by L5."""

    project: str | None = None
    claim: str
    weight: float = 1.0
    verified: bool = False
    evidence: list[Evidence] = Field(default_factory=list)


class CandidateFeatures(BaseModel):
    """Identity-blind candidate representation passed to L7 Final Evaluator."""

    candidate_id: str
    skills: list[SkillClaim] = Field(default_factory=list)
    roles: list[RoleEntry] = Field(default_factory=list)
    oss: list[OSSSignal] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "degraded", "failed", "blocked"] = "ok"
