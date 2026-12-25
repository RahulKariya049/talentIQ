"""Focused unit tests for L4 Verifier (proof levels, implied evidence, and penalties)."""

from __future__ import annotations

from pathlib import Path

from backend.layers.extractor import extract_resume
from backend.layers.ingest import ingest_file
from backend.layers.normalizer import Taxonomy, normalize_extraction
from backend.layers.verifier import verify_claims
from backend.llm.cache import LLMCache
from backend.llm.client import FakeLLMClient
from backend.schemas import ExtractedBullet, ExtractedRole, ExtractedSkill, Extraction

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
RECORDED_DIR = FIXTURES_DIR / "recorded_llm"


def test_proof_levels_on_normal_fixture(tmp_path: Path) -> None:
    """Recorded normal_resume fixture gets level 3 for demonstrated skills and level 0 for filler."""
    ingest = ingest_file(FIXTURES_DIR / "normal_resume.pdf")
    recorded = (RECORDED_DIR / "normal_resume.json").read_text(encoding="utf-8")
    client = FakeLLMClient([recorded], model_id="fake-v1")
    ext = extract_resume(ingest, llm_mode="live", client=client, cache=LLMCache(tmp_path / "llm"))
    norm = normalize_extraction(ext.extraction)
    ver = verify_claims(ext.extraction, norm, ingest.source_text)

    by_id = {s.canonical_id: s for s in ver.skills}
    assert by_id["python"].proof_level == 3  # action verb + >6m role
    assert by_id["fastapi"].proof_level == 3
    assert by_id["postgresql"].proof_level == 3  # action verb + 35% outcome
    assert by_id["docker"].proof_level == 0  # listed only
    assert by_id["git"].proof_level == 0  # listed only


def test_listed_only_is_level_0_and_implied_flask_to_python() -> None:
    """Listed-only skills are level 0; Flask bullet implies Python capped at level 2."""
    text = (
        "Skills: Redis, Flask\n"
        "Acme - Engineer (2024-01 to 2024-03)\n"
        "- Built REST APIs with Flask."
    )
    extraction = Extraction(
        skills_listed=[
            ExtractedSkill(text="Redis", quote="Skills: Redis, Flask"),
            ExtractedSkill(text="Flask", quote="Skills: Redis, Flask"),
        ],
        roles=[
            ExtractedRole(
                company="Acme",
                title="Engineer",
                start="2024-01",
                end="2024-03",
                employment_type="full_time",
                header_quote="Acme - Engineer (2024-01 to 2024-03)",
                bullets=[ExtractedBullet(quote="- Built REST APIs with Flask.", tools=["Flask"])],
            )
        ],
    )
    tax = Taxonomy.from_json()
    norm = normalize_extraction(extraction, taxonomy=tax)
    ver = verify_claims(extraction, norm, text, taxonomy=tax)

    by_id = {s.canonical_id: s for s in ver.skills}
    assert by_id["redis"].proof_level == 0
    assert by_id["flask"].proof_level == 2
    assert by_id["python"].proof_level == 2
    assert by_id["python"].implied is True
    assert by_id["python"].evidence


def test_penalties_itemized_with_evidence() -> None:
    """FILLER_HEAVY, TECH_TIMELINE, OVERLAPPING_FT_ROLES, and VAGUE_BULLETS trigger with evidence."""
    skills = ["Python", "Docker", "Kubernetes", "Redis", "GraphQL", "React", "AWS", "GCP", "Go"]
    text = (
        "Skills: " + ", ".join(skills) + "\n"
        "15 years of FastAPI experience.\n"
        "Alpha Corp - SWE (2023-01 to 2024-01)\n"
        "- Worked on backend tasks.\n"
        "Beta Corp - SWE (2023-06 to 2024-06)\n"
        "- Helped team with services."
    )
    extraction = Extraction(
        skills_listed=[ExtractedSkill(text=s, quote="Skills: " + ", ".join(skills)) for s in skills],
        roles=[
            ExtractedRole(
                company="Alpha Corp",
                title="SWE",
                start="2023-01",
                end="2024-01",
                employment_type="full_time",
                header_quote="Alpha Corp - SWE (2023-01 to 2024-01)",
                bullets=[ExtractedBullet(quote="- Worked on backend tasks.", tools=[])],
            ),
            ExtractedRole(
                company="Beta Corp",
                title="SWE",
                start="2023-06",
                end="2024-06",
                employment_type="full_time",
                header_quote="Beta Corp - SWE (2023-06 to 2024-06)",
                bullets=[ExtractedBullet(quote="- Helped team with services.", tools=[])],
            ),
        ],
    )
    ver = verify_claims(extraction, normalize_extraction(extraction), text, reference_year=2026)

    flags_by_id = {f.id: f for f in ver.flags}
    assert "FILLER_HEAVY" in flags_by_id
    assert flags_by_id["FILLER_HEAVY"].points > 0
    assert flags_by_id["FILLER_HEAVY"].evidence

    assert "TECH_TIMELINE" in flags_by_id
    assert flags_by_id["TECH_TIMELINE"].points == 5.0
    assert flags_by_id["TECH_TIMELINE"].evidence

    assert "OVERLAPPING_FT_ROLES" in flags_by_id
    assert flags_by_id["OVERLAPPING_FT_ROLES"].points == 3.0
    assert flags_by_id["OVERLAPPING_FT_ROLES"].evidence

    assert "VAGUE_BULLETS" in flags_by_id
    assert flags_by_id["VAGUE_BULLETS"].points == 5.0
    assert flags_by_id["VAGUE_BULLETS"].evidence
