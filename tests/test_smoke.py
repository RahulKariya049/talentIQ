"""Smoke tests for TalentIQ v2 M0 skeleton."""

from talentiq.schemas import CandidateFeatures, Extraction, SkillClaim


def test_m0_schemas_instantiate() -> None:
    """Verify core v2 schema contracts instantiate cleanly."""
    extraction = Extraction()
    assert extraction.roles == []

    claim = SkillClaim(raw="Python", canonical_id="python", proof_level=2)
    features = CandidateFeatures(candidate_id="cand-001", skills=[claim])
    assert features.status == "ok"
    assert features.skills[0].proof_level == 2
