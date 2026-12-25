"""Focused unit tests for L3 Skill Normalizer and structured taxonomy."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from backend.layers.normalizer import (
    Taxonomy,
    normalize_extraction,
    normalize_skill,
    save_emerging_skills,
)
from backend.schemas import (
    ExtractedBullet,
    ExtractedProject,
    ExtractedRole,
    ExtractedSkill,
    Extraction,
)


class _FakeEmbedder:
    """Deterministic unit-vector embedder for offline Tier 3 tests."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = [self._vectors.get(t.lower(), [0.0, 0.0, 1.0]) for t in texts]
        return np.asarray(rows, dtype=np.float32)


def test_tier1_alias_and_tier2_fuzzy_resolution() -> None:
    """Alias lookup runs first; typos resolve via Tier 2 fuzzy with tier logged."""
    tax = Taxonomy.from_json()

    pg = normalize_skill("postgres", taxonomy=tax, in_skills_section=True)
    assert pg.canonical_id == "postgresql"
    assert pg.tier == "alias"
    assert pg.confidence == 1.0

    k8s = normalize_skill("k8s", taxonomy=tax, in_skills_section=True)
    assert k8s.canonical_id == "kubernetes"
    assert k8s.tier == "alias"

    fuzzy = normalize_skill("Kubernetess", taxonomy=tax, in_skills_section=True)
    assert fuzzy.canonical_id == "kubernetes"
    assert fuzzy.tier == "fuzzy"
    assert 0.90 <= fuzzy.confidence < 1.0


def test_tier3_embedding_resolution() -> None:
    """Terms missing from alias/fuzzy resolve via Tier 3 when cosine sim >= threshold."""
    tax = Taxonomy.from_json()
    embedder = _FakeEmbedder(
        {
            "kubernetes": [1.0, 0.0, 0.0],
            "container orchestration engine": [0.95, 0.31, 0.0],
            "quantum origami": [0.0, 1.0, 0.0],
        }
    )

    hit = normalize_skill(
        "container orchestration engine",
        taxonomy=tax,
        embedder=embedder,
        embedding_threshold=0.78,
    )
    assert hit.canonical_id == "kubernetes"
    assert hit.tier == "embedding"
    assert hit.confidence >= 0.78

    miss = normalize_skill(
        "quantum origami",
        taxonomy=tax,
        embedder=embedder,
        embedding_threshold=0.78,
    )
    assert miss.canonical_id is None
    assert miss.tier == "unresolved"


def test_ambiguous_terms_go_r_spring() -> None:
    """Go, R, and Spring resolve in tech context and stay unresolved in non-tech context."""
    tax = Taxonomy.from_json()

    # Go
    go_tech = normalize_skill(
        "Go", context="Built gRPC backend microservices in Go and Docker.", taxonomy=tax
    )
    assert go_tech.canonical_id == "go"
    assert go_tech.ambiguous_disambiguated is True

    go_verb = normalize_skill(
        "Go", context="Helped the product go live across three regions.", taxonomy=tax
    )
    assert go_verb.canonical_id is None
    assert go_verb.tier == "unresolved"

    # R
    r_tech = normalize_skill(
        "R", context="Built regression models in R using ggplot and tidyverse.", taxonomy=tax
    )
    assert r_tech.canonical_id == "r"
    assert r_tech.ambiguous_disambiguated is True

    r_nontech = normalize_skill(
        "R", context="Supported the R&D department operations.", taxonomy=tax
    )
    assert r_nontech.canonical_id is None
    assert r_nontech.tier == "unresolved"

    # Spring
    spring_tech = normalize_skill(
        "Spring", context="Developed Java REST APIs with Spring and Hibernate.", taxonomy=tax
    )
    assert spring_tech.canonical_id == "spring_boot"
    assert spring_tech.ambiguous_disambiguated is True

    spring_season = normalize_skill(
        "Spring", context="Completed Spring 2023 internship cohort.", taxonomy=tax
    )
    assert spring_season.canonical_id is None
    assert spring_season.tier == "unresolved"


def test_unresolved_skills_land_in_emerging_skills(tmp_path: Path) -> None:
    """normalize_extraction covers skills, bullet tools, and project tech_stack; logs unresolved."""
    extraction = Extraction(
        skills_listed=[
            ExtractedSkill(text="Python", quote="Skills: Python, QuantumWidget"),
            ExtractedSkill(text="QuantumWidget", quote="Skills: Python, QuantumWidget"),
        ],
        roles=[
            ExtractedRole(
                company="Acme",
                title="SWE",
                header_quote="Acme - SWE",
                bullets=[
                    ExtractedBullet(
                        quote="Built APIs with FastAPI and PostrgreSQL.",
                        tools=["FastAPI", "PostrgreSQL"],
                    )
                ],
            )
        ],
        projects=[
            ExtractedProject(
                name="CLI Tool",
                tech_stack=["Docker", "QuantumWidget"],
                header_quote="CLI Tool (Docker)",
            )
        ],
    )

    result = normalize_extraction(extraction)

    assert result.tier_counts["alias"] == 3  # Python, FastAPI, Docker
    assert result.tier_counts["fuzzy"] == 1  # PostrgreSQL
    assert result.tier_counts["unresolved"] == 2  # QuantumWidget x2
    assert len(result.emerging_skills) == 1
    assert result.emerging_skills[0].normalized == "quantumwidget"
    assert result.emerging_skills[0].count == 2

    db_path = tmp_path / "talentiq.db"
    save_emerging_skills(db_path, result.emerging_skills)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT normalized, count FROM emerging_skills WHERE normalized = ?",
            ("quantumwidget",),
        ).fetchone()
    assert row == ("quantumwidget", 2)


def test_taxonomy_hierarchy_parents() -> None:
    """Verify parent links exist in taxonomy.json (used for implied evidence in M4)."""
    tax = Taxonomy.from_json()
    assert "python" in tax.parents_of("flask")
    assert "sql" in tax.parents_of("postgresql")
    assert "java" in tax.parents_of("spring_boot")
    assert "flask" in tax.children_of("python")
