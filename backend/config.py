"""Typed configuration loader for config/scoring.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORING_CONFIG_PATH = REPO_ROOT / "config" / "scoring.yaml"


class SkillMatchConfig(BaseModel):
    exact: float = 1.00
    child_of_req: float = 0.80
    parent_of_req: float = 0.40
    sibling_weight: float = 0.50
    sibling_sim_threshold: float = 0.75


class RequirementWeightsConfig(BaseModel):
    required: float = 1.0
    preferred: float = 0.4
    ignore: float = 0.0


class ExperienceConfig(BaseModel):
    k_exp: float = 24.0
    recency_half_life_years: float = 4.0
    type_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "full_time": 1.0,
            "contract": 0.8,
            "freelance": 0.7,
            "internship": 0.6,
            "unknown": 0.6,
        }
    )
    tier_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "tier1": 1.0,
            "tier2": 0.8,
            "tier3": 0.6,
            "unknown": 0.6,
        }
    )


class OSSConfig(BaseModel):
    k_oss: float = 2.0
    unverified_mult: float = 0.7


class WeightsConfig(BaseModel):
    skill_fit: float = 0.60
    experience: float = 0.30
    oss: float = 0.10


class FillerHeavyConfig(BaseModel):
    min_listed_skills: int = 8
    unsupported_ratio_threshold: float = 0.40
    scale: float = 25.0
    max_points: float = 15.0


class JDMirroringConfig(BaseModel):
    max_points: float = 10.0


class PerSkillPenaltyConfig(BaseModel):
    points_per_skill: float = 5.0
    max_points: float = 10.0


class OverlappingRolesConfig(BaseModel):
    min_overlap_months: float = 3.0
    points_per_overlap: float = 3.0
    max_points: float = 6.0


class VagueBulletsConfig(BaseModel):
    ratio_threshold: float = 0.60
    max_points: float = 5.0


class PenaltiesConfig(BaseModel):
    max_total: float = 30.0
    filler_heavy: FillerHeavyConfig = Field(default_factory=FillerHeavyConfig)
    jd_mirroring: JDMirroringConfig = Field(default_factory=JDMirroringConfig)
    impossible_tenure: PerSkillPenaltyConfig = Field(default_factory=PerSkillPenaltyConfig)
    tech_timeline: PerSkillPenaltyConfig = Field(default_factory=PerSkillPenaltyConfig)
    overlapping_ft_roles: OverlappingRolesConfig = Field(default_factory=OverlappingRolesConfig)
    vague_bullets: VagueBulletsConfig = Field(default_factory=VagueBulletsConfig)


class MustHaveGateConfig(BaseModel):
    min_coverage: float = 0.30
    cap_score: float = 49.0


class TiersConfig(BaseModel):
    strong: float = 70.0
    possible: float = 50.0


class ScoringConfig(BaseModel):
    """All tunable scoring weights, multipliers, and penalty thresholds."""

    proof_mult: dict[int, float] = Field(
        default_factory=lambda: {0: 0.15, 1: 0.50, 2: 0.80, 3: 1.00}
    )
    skill_match: SkillMatchConfig = Field(default_factory=SkillMatchConfig)
    requirement_weights: RequirementWeightsConfig = Field(default_factory=RequirementWeightsConfig)
    experience: ExperienceConfig = Field(default_factory=ExperienceConfig)
    oss: OSSConfig = Field(default_factory=OSSConfig)
    weights: WeightsConfig = Field(default_factory=WeightsConfig)
    penalties: PenaltiesConfig = Field(default_factory=PenaltiesConfig)
    must_have_gate: MustHaveGateConfig = Field(default_factory=MustHaveGateConfig)
    tiers: TiersConfig = Field(default_factory=TiersConfig)


def load_scoring_config(path: Path | None = None) -> ScoringConfig:
    """Load ScoringConfig from YAML (defaults to config/scoring.yaml)."""
    cfg_path = path or DEFAULT_SCORING_CONFIG_PATH
    if not cfg_path.is_file():
        return ScoringConfig()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return ScoringConfig.model_validate(raw)
