"""Focused unit tests for L2 Extractor, L2v Validator, L2f Fallback, and LLM Cache."""

from __future__ import annotations

import json
from pathlib import Path

from backend.layers.extractor import extract_resume
from backend.layers.gate import check_integrity
from backend.layers.ingest import ingest_file
from backend.layers.validator import ground_extraction
from backend.llm.cache import LLMCache
from backend.llm.client import FakeLLMClient
from backend.schemas import ExtractedSkill, Extraction

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
RECORDED_DIR = FIXTURES_DIR / "recorded_llm"


def test_fixtures_extract_with_recorded_fake_llm(tmp_path: Path) -> None:
    """Clean PDF fixtures extract cleanly using recorded fake LLM responses."""
    cache = LLMCache(cache_dir=tmp_path / "llm")
    for stem in ("normal_resume", "dark_bg_resume"):
        ingest = ingest_file(FIXTURES_DIR / f"{stem}.pdf")
        gate = check_integrity(ingest)
        assert gate.status == "ok"

        recorded = (RECORDED_DIR / f"{stem}.json").read_text(encoding="utf-8")
        client = FakeLLMClient([recorded], model_id="fake-recorded-v1")
        result = extract_resume(ingest, llm_mode="live", client=client, cache=cache)

        assert result.status == "ok"
        assert result.source == "llm"
        assert result.stats["ungrounded_count"] == 0
        assert result.stats["llm_calls"] == 1
        assert len(result.extraction.skills_listed) == 5
        assert len(result.extraction.roles) == 1
        assert result.evidence
        # Every recomputed evidence slice must match source_text verbatim.
        for ev in result.evidence:
            assert ingest.source_text[ev.start : ev.end] == ev.text


def test_fabricated_quote_dropped_and_counted() -> None:
    """Ungrounded quotes are dropped, counted, flagged, and >30% marks degraded."""
    ingest = ingest_file(FIXTURES_DIR / "normal_resume.pdf")
    extraction = Extraction(
        skills_listed=[
            ExtractedSkill(text="Python", quote="Python, FastAPI, PostgreSQL, Docker, Git"),
            ExtractedSkill(text="Rust", quote="Architected distributed consensus engine in Rust."),
        ]
    )
    validated = ground_extraction(extraction, ingest.source_text)

    assert len(validated.extraction.skills_listed) == 1
    assert validated.extraction.skills_listed[0].text == "Python"
    assert validated.ungrounded_count == 1
    assert validated.total_items == 2
    assert validated.status == "degraded"  # 50% > 30%
    assert any(f.id == "UNGROUNDED_CLAIM" and f.severity == "info" for f in validated.flags)


def test_invalid_json_retries_once_then_falls_back(tmp_path: Path) -> None:
    """Invalid JSON triggers exactly one retry with error feedback, then L2f fallback."""
    ingest = ingest_file(FIXTURES_DIR / "normal_resume.pdf")
    cache = LLMCache(cache_dir=tmp_path / "llm")
    client = FakeLLMClient(["not json at all", "{bad json"], model_id="fake-broken-v1")

    result = extract_resume(ingest, llm_mode="live", client=client, cache=cache)

    assert client.call_count == 2
    assert "previous response was invalid" in client.calls[1][1].lower()
    assert result.status == "degraded"
    assert result.source == "fallback"
    assert result.stats["fallback_reason"] == "validation_failed_twice"
    assert any(f.id == "FALLBACK_PARSER" for f in result.flags)
    # Failures must never be cached.
    assert not list((tmp_path / "llm").glob("*.json")) if (tmp_path / "llm").exists() else True


def test_llm_mode_off_works_end_to_end(tmp_path: Path) -> None:
    """LLM_MODE=off runs deterministically via L2f fallback with zero LLM calls."""
    ingest = ingest_file(FIXTURES_DIR / "normal_resume.pdf")
    cache = LLMCache(cache_dir=tmp_path / "llm")

    result = extract_resume(ingest, llm_mode="off", cache=cache)

    assert result.status == "degraded"
    assert result.source == "fallback"
    assert result.stats["llm_calls"] == 0
    skill_names = {s.text for s in result.extraction.skills_listed}
    assert {"Python", "FastAPI", "PostgreSQL", "Docker"}.issubset(skill_names)
    assert len(result.extraction.roles) == 1
    assert result.extraction.roles[0].company == "Acme Software"


def test_cache_hit_avoids_second_llm_call(tmp_path: Path) -> None:
    """Second call with identical llm_text, prompt, schema, and model hits disk cache."""
    ingest = ingest_file(FIXTURES_DIR / "normal_resume.pdf")
    cache = LLMCache(cache_dir=tmp_path / "llm")
    recorded = (RECORDED_DIR / "normal_resume.json").read_text(encoding="utf-8")
    client = FakeLLMClient([recorded], model_id="fake-cache-v1")

    first = extract_resume(ingest, llm_mode="live", client=client, cache=cache)
    second = extract_resume(ingest, llm_mode="live", client=client, cache=cache)

    assert first.source == "llm"
    assert second.source == "cache"
    assert second.stats["cache_hit"] is True
    assert second.stats["llm_calls"] == 0
    assert client.call_count == 1
    # Verify cache file metadata exists and has no failure entries.
    cache_files = list((tmp_path / "llm").glob("*.json"))
    assert len(cache_files) == 1
    entry = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert entry["model_id"] == "fake-cache-v1"
    assert entry["prompt_version"] == "extract_v1"
    assert entry["raw_response"] == recorded


def test_cache_only_miss_falls_back_without_calling_client(tmp_path: Path) -> None:
    """LLM_MODE=cache_only never calls the LLM client on a cache miss."""
    ingest = ingest_file(FIXTURES_DIR / "normal_resume.pdf")
    cache = LLMCache(cache_dir=tmp_path / "llm")
    client = FakeLLMClient(["{}"], model_id="fake-never-called")

    result = extract_resume(ingest, llm_mode="cache_only", client=client, cache=cache)

    assert client.call_count == 0
    assert result.source == "fallback"
    assert result.status == "degraded"
    assert result.stats["fallback_reason"] == "cache_miss"
