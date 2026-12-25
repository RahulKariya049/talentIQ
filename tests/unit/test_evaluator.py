"""Focused unit tests for L5 Signals, L6 JD Analyzer, L7 Evaluator, and CLI score."""

from __future__ import annotations

from pathlib import Path

from backend import cli
from backend.config import ScoringConfig, load_scoring_config
from backend.layers.evaluator import score
from backend.layers.jd_analyzer import JDAnalysis, JDRequirement, analyze_jd
from backend.layers.normalizer import NormalizationResult, Taxonomy
from backend.layers.signals import build_candidate_features
from backend.layers.verifier import VerificationResult
from backend.schemas import (
    CandidateFeatures,
    ExtractedOSS,
    ExtractedRole,
    Extraction,
    Flag,
    RoleEntry,
    SkillClaim,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def test_candidate_features_has_no_identity_fields() -> None:
    """L7 input type CandidateFeatures must be identity-blind by construction."""
    forbidden = {"name", "email", "phone", "photo", "gender", "age", "address"}
    assert forbidden.isdisjoint(set(CandidateFeatures.model_fields.keys()))


def test_evaluator_is_pure_and_breakdown_sums_exactly() -> None:
    """Repeated score() calls are identical and sum(items.points) == final_score."""
    tax = Taxonomy.from_json()
    cfg = load_scoring_config()
    jd = JDAnalysis(
        title="Backend Engineer",
        requirements=[
            JDRequirement(canonical_id="python", raw="Python", label="Python", importance="required"),
            JDRequirement(canonical_id="fastapi", raw="FastAPI", label="FastAPI", importance="must_have"),
            JDRequirement(canonical_id="docker", raw="Docker", label="Docker", importance="preferred"),
        ],
    )
    features = CandidateFeatures(
        candidate_id="cand-1",
        skills=[
            SkillClaim(raw="Python", canonical_id="python", proof_level=3, confidence=1.0),
            SkillClaim(raw="FastAPI", canonical_id="fastapi", proof_level=2, confidence=1.0),
        ],
        roles=[
            RoleEntry(
                company="Google",
                title="Software Engineer",
                months=24.0,
                employment_type="full_time",
                company_tier="tier1",
                evidenced_skill_ids=["python", "fastapi"],
            )
        ],
        flags=[
            Flag(id="VAGUE_BULLETS", severity="penalty", points=5.0, message="vague")
        ],
    )

    first = score(features, jd, cfg, taxonomy=tax)
    second = score(features, jd, cfg, taxonomy=tax)

    assert first == second
    assert round(sum(item.points for item in first.items), 2) == first.final_score
    assert first.penalties_applied == 5.0
    assert first.gaps  # Docker missing -> gap with taxonomy suggestion


def test_must_have_gate_caps_score_and_sums_exactly() -> None:
    """Missing must-have requirement caps final score at 49 and items still sum exactly."""
    tax = Taxonomy.from_json()
    cfg = ScoringConfig()
    jd = JDAnalysis(
        title="ML Engineer",
        requirements=[
            JDRequirement(canonical_id="python", raw="Python", label="Python", importance="required"),
            JDRequirement(canonical_id="kubernetes", raw="Kubernetes", label="Kubernetes", importance="must_have"),
        ],
    )
    features = CandidateFeatures(
        candidate_id="cand-2",
        skills=[SkillClaim(raw="Python", canonical_id="python", proof_level=3)],
        roles=[
            RoleEntry(
                company="Stripe",
                title="ML Engineer",
                months=36.0,
                employment_type="full_time",
                company_tier="tier1",
                evidenced_skill_ids=["python"],
            )
        ],
    )

    res = score(features, jd, cfg, taxonomy=tax)
    assert res.must_have_capped is True
    assert res.final_score == 49.0
    assert round(sum(item.points for item in res.items), 2) == res.final_score


def test_jd_analyzer_and_signals() -> None:
    """L6 classifies required/preferred/must_have; L5 resolves company tier and OSS."""
    tax = Taxonomy.from_json()
    jd_text = (
        "Senior Backend Engineer\n"
        "Required:\n"
        "- 3+ years of Python and PostgreSQL\n"
        "- Must-have: FastAPI\n"
        "Nice to have:\n"
        "- Docker and Kubernetes\n"
    )
    jd = analyze_jd(jd_text, taxonomy=tax)
    by_id = {r.canonical_id: r for r in jd.requirements}
    assert jd.seniority == "senior"
    assert jd.min_years == 3.0
    assert by_id["fastapi"].importance == "must_have"
    assert by_id["python"].importance == "required"
    assert by_id["docker"].importance == "preferred"

    extraction = Extraction(
        roles=[
            ExtractedRole(
                company="Stripe",
                title="Backend Engineer",
                start="2024-01",
                end="present",
                employment_type="full_time",
                header_quote="Stripe - Backend Engineer",
            )
        ],
        open_source=[
            ExtractedOSS(project="FastAPI", claim="Merged PR", quote="Merged PR to FastAPI")
        ],
    )
    features = build_candidate_features(
        "cand-3",
        extraction,
        VerificationResult(),
        NormalizationResult(),
        "Merged PR to FastAPI",
        reference_year=2026,
        reference_month=12,
    )
    assert features.roles[0].company_tier == "tier1"
    assert features.roles[0].months == 35.0
    assert features.oss[0].weight == 1.5
    assert features.oss[0].verified is False


def test_cli_score_prints_ranked_table_and_blocked(tmp_path: Path, capsys) -> None:
    """python -m backend.cli score <resumes_dir> <jd.txt> ranks fixtures and isolates blocked."""
    jd_file = tmp_path / "jd.txt"
    jd_file.write_text(
        "Backend Engineer\nRequired:\n- Python\n- FastAPI\n- PostgreSQL\nPreferred:\n- Docker\n",
        encoding="utf-8",
    )

    rc = cli.main(["score", str(FIXTURES_DIR), str(jd_file), "--llm-mode", "off"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "normal_resume.pdf" in out
    assert "dark_bg_resume.pdf" in out
    assert "Blocked (excluded from ranking):" in out
    assert "hidden_instruction_resume.pdf" in out
