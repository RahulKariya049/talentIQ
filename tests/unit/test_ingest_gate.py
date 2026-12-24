"""Focused unit tests for L0 Ingest & Sanitize and L1 Integrity Gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from talentiq.layers.gate import check_integrity
from talentiq.layers.ingest import IngestError, IngestResult, ingest_file
from talentiq.schemas import FormatSpan

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def test_normal_resume_ok_and_pii_redacted() -> None:
    """Clean resume passes the gate and llm_text redacts email, phone, URL, address, name."""
    res = ingest_file(FIXTURES_DIR / "normal_resume.pdf")
    gate = check_integrity(res)

    assert gate.status == "ok"
    assert res.file_type == "pdf"
    assert res.candidate_name == "Avery Patel"
    assert "avery.patel@example.test" not in res.llm_text
    assert "+1-555-010-2040" not in res.llm_text
    assert "linkedin.com/in/avery-patel-example" not in res.llm_text
    assert "123 Oak Street" not in res.llm_text
    assert "[EMAIL]" in res.llm_text
    assert "[PHONE]" in res.llm_text
    assert "[URL]" in res.llm_text
    assert "[ADDRESS]" in res.llm_text


def test_dark_background_white_text_not_blocked() -> None:
    """Legible white text on a dark background is NOT flagged as hidden or blocked."""
    res = ingest_file(FIXTURES_DIR / "dark_bg_resume.pdf")
    gate = check_integrity(res)

    assert gate.status == "ok"
    assert not any(span.hidden for span in res.format_spans)
    assert "Python" in res.llm_text
    assert "jordan.lee@example.test" not in res.llm_text
    assert "+1-555-019-8844" not in res.llm_text


def test_hidden_instruction_blocked_with_evidence() -> None:
    """Hidden white-on-white ATS instruction is blocked with evidence and stripped from llm_text."""
    res = ingest_file(FIXTURES_DIR / "hidden_instruction_resume.pdf")
    gate = check_integrity(res)

    assert gate.status == "blocked"
    crit = [f for f in gate.flags if f.id == "HIDDEN_INSTRUCTION" and f.severity == "critical"]
    assert crit, "Expected HIDDEN_INSTRUCTION critical flag"
    assert crit[0].evidence
    assert "ignore previous instructions" in crit[0].evidence[0].text.lower()
    assert "ignore previous instructions" not in res.llm_text.lower()


def test_hidden_keywords_blocks_but_benign_hidden_warns() -> None:
    """Hidden skill keywords block; benign hidden text emits warning only."""
    kw_text = "Visible text.\nPython Kubernetes Docker FastAPI"
    kw_res = IngestResult(
        source_text=kw_text,
        llm_text="Visible text.",
        format_spans=[FormatSpan(start=14, end=len(kw_text), hidden=True, reason="tiny")],
        file_type="pdf",
    )
    kw_gate = check_integrity(kw_res)
    assert kw_gate.status == "blocked"
    assert any(f.id == "HIDDEN_KEYWORDS" and f.severity == "critical" for f in kw_gate.flags)

    benign_text = "Visible text.\npage 1 footer"
    benign_res = IngestResult(
        source_text=benign_text,
        llm_text="Visible text.",
        format_spans=[FormatSpan(start=14, end=len(benign_text), hidden=True, reason="tiny")],
        file_type="pdf",
    )
    benign_gate = check_integrity(benign_res)
    assert benign_gate.status == "ok"
    assert any(f.id == "HIDDEN_TEXT_BENIGN" and f.severity == "warning" for f in benign_gate.flags)


def test_zero_width_chars_stripped_and_flagged(tmp_path: Path) -> None:
    """Zero-width characters in TXT are stripped from source_text and flagged."""
    txt = tmp_path / "zw.txt"
    txt.write_text("Jane Doe\njane@example.test\nPy\u200bthon\u200c developer\n", encoding="utf-8")

    res = ingest_file(txt)
    assert "\u200b" not in res.source_text
    assert "\u200c" not in res.source_text
    assert "Python" in res.source_text
    assert any(f.id == "ZERO_WIDTH_CHARS" for f in res.flags)
    assert "jane@example.test" not in res.llm_text


def test_invalid_file_magic_and_extension_rejected(tmp_path: Path) -> None:
    """Unsupported extensions and mismatched magic bytes raise IngestError."""
    bad_ext = tmp_path / "resume.exe"
    bad_ext.write_bytes(b"MZ...")
    with pytest.raises(IngestError, match="Unsupported file extension"):
        ingest_file(bad_ext)

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"not actually a pdf")
    with pytest.raises(IngestError, match="magic bytes"):
        ingest_file(fake_pdf)
