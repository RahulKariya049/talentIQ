"""L0 Ingest & Sanitize: deterministic file validation, extraction, and PII redaction."""

from __future__ import annotations

import logging
import re
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Literal

import pymupdf as fitz
from docx import Document
from docx.oxml.ns import qn
from pydantic import BaseModel, Field

from talentiq.schemas import Flag, FormatSpan

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PAGES = 10
DEFAULT_LLM_MAX_CHARS = 12_000
MIN_CONTRAST_RATIO = 1.3
MIN_FONT_SIZE_PT = 2.0
OFF_PAGE_TOLERANCE_PT = 2.0

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# Zero-width and invisible formatting characters to strip and flag.
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad\u180e]")
# Control characters except tab (\x09), newline (\x0a), and carriage return (\x0d).
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Deterministic PII redaction patterns (applied only to llm_text, never source_text).
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]\d{4}(?!\w)"
    r"|(?<!\w)\+\d{10,15}(?!\w)"
)
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"')]+|\blinkedin\.com/in/[A-Za-z0-9_-]+/?", re.IGNORECASE
)
ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-zA-Z0-9.-]+\s+){1,4}"
    r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|Lane|Ln|Way|Court|Ct|Place|Pl)\.?\b",
    re.IGNORECASE,
)

# Headings that must NOT be mistaken for a candidate name on line 1.
_NON_NAME_WORDS = {
    "resume",
    "cv",
    "curriculum",
    "vitae",
    "summary",
    "profile",
    "objective",
    "experience",
    "education",
    "skills",
    "projects",
    "certifications",
    "contact",
    "engineer",
    "developer",
    "analyst",
    "manager",
    "scientist",
    "architect",
}
_NAME_LINE_RE = re.compile(r"^[A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?$")


class IngestError(ValueError):
    """Raised when an uploaded resume fails validation or cannot be parsed."""


class IngestResult(BaseModel):
    """Output contract of L0 Ingest & Sanitize."""

    source_text: str
    llm_text: str
    format_spans: list[FormatSpan] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    file_type: Literal["pdf", "docx", "txt"]
    page_count: int = 1
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    candidate_name: str | None = None


def _srgb_int_to_rgb(color: int) -> tuple[float, float, float]:
    """Convert a 24-bit sRGB integer (0xRRGGBB) to normalized RGB floats."""
    r = ((color >> 16) & 0xFF) / 255.0
    g = ((color >> 8) & 0xFF) / 255.0
    b = (color & 0xFF) / 255.0
    return (r, g, b)


def _hex_to_rgb(hex_str: str | None) -> tuple[float, float, float] | None:
    """Convert a 6-char hex color string (without or with #) to normalized RGB."""
    if not hex_str:
        return None
    cleaned = hex_str.strip().lstrip("#")
    if cleaned.lower() == "auto" or len(cleaned) != 6:
        return None
    try:
        r = int(cleaned[0:2], 16) / 255.0
        g = int(cleaned[2:4], 16) / 255.0
        b = int(cleaned[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return None


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    """Compute WCAG relative luminance for an sRGB color in [0, 1]."""

    def _channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def _contrast_ratio(
    fg: tuple[float, float, float], bg: tuple[float, float, float]
) -> float:
    """Compute WCAG contrast ratio (>= 1.0) between foreground and background colors."""
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _normalize_fill_color(fill: object) -> tuple[float, float, float] | None:
    """Normalize a PyMuPDF drawing fill tuple to RGB floats."""
    if fill is None:
        return None
    if isinstance(fill, (tuple, list)):
        if len(fill) == 3:
            return (float(fill[0]), float(fill[1]), float(fill[2]))
        if len(fill) == 1:
            g = float(fill[0])
            return (g, g, g)
    return None


def _background_at_bbox(
    bbox: fitz.Rect,
    filled_rects: list[tuple[fitz.Rect, tuple[float, float, float]]],
) -> tuple[float, float, float]:
    """Return the topmost filled rectangle color covering the span center, else white."""
    cx = (bbox.x0 + bbox.x1) / 2.0
    cy = (bbox.y0 + bbox.y1) / 2.0
    center = fitz.Point(cx, cy)
    # Iterate backwards so later-drawn fills (on top) take precedence.
    for rect, rgb in reversed(filled_rects):
        if rect.contains(center):
            return rgb
    return (1.0, 1.0, 1.0)


def _strip_invisible_chars(text: str) -> tuple[str, int, int]:
    """Strip zero-width and control characters; return (cleaned, zw_count, ctrl_count)."""
    cleaned, zw_count = ZERO_WIDTH_RE.subn("", text)
    cleaned, ctrl_count = CONTROL_CHAR_RE.subn("", cleaned)
    return cleaned, zw_count, ctrl_count


def _validate_file(path: Path, data: bytes) -> Literal["pdf", "docx", "txt"]:
    """Validate extension, size limit, and magic bytes."""
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestError(f"Unsupported file extension: {ext or '<none>'}")
    if len(data) == 0:
        raise IngestError("File is empty.")
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise IngestError(
            f"File exceeds {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit."
        )

    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise IngestError("File does not have valid PDF magic bytes.")
        return "pdf"

    if ext == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise IngestError("File does not have valid DOCX/ZIP magic bytes.")
        try:
            with zipfile.ZipFile(BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise IngestError("ZIP archive is not a valid DOCX document.")
        except zipfile.BadZipFile as exc:
            raise IngestError("Corrupted DOCX archive.") from exc
        return "docx"

    # .txt
    if b"\x00" in data:
        raise IngestError("TXT file contains binary null bytes.")
    return "txt"


def _order_pdf_blocks(blocks: list[dict], page_width: float) -> list[dict]:
    """Order PDF text blocks stably, separating simple 2-column layouts."""
    text_blocks = [b for b in blocks if b.get("type") == 0 and b.get("lines")]
    if len(text_blocks) < 4 or page_width <= 0:
        return sorted(text_blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

    mid_x = page_width * 0.45
    spanning_threshold = page_width * 0.60

    left_blocks = []
    right_blocks = []
    spanning_blocks = []
    for b in text_blocks:
        x0, _y0, x1, _y1 = b["bbox"]
        if (x1 - x0) >= spanning_threshold:
            spanning_blocks.append(b)
        elif x0 >= mid_x:
            right_blocks.append(b)
        else:
            left_blocks.append(b)

    # Only treat as 2-column if both columns actually have blocks.
    if left_blocks and right_blocks:
        spanning_blocks.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
        left_blocks.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
        right_blocks.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
        top_y = min(b["bbox"][1] for b in left_blocks + right_blocks)
        top_spans = [b for b in spanning_blocks if b["bbox"][1] < top_y]
        rest_spans = [b for b in spanning_blocks if b["bbox"][1] >= top_y]
        return top_spans + left_blocks + right_blocks + rest_spans

    return sorted(text_blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))


def _extract_pdf(
    data: bytes,
) -> tuple[str, list[FormatSpan], int, int, int]:
    """Extract text and FormatSpans from PDF bytes with background-aware contrast checks."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise IngestError(f"Failed to open PDF: {exc}") from exc

    if doc.page_count > MAX_PAGES:
        page_count = doc.page_count
        doc.close()
        raise IngestError(f"PDF exceeds {MAX_PAGES} page limit ({page_count} pages).")

    parts: list[str] = []
    spans: list[FormatSpan] = []
    cursor = 0
    total_zw = 0
    total_ctrl = 0
    page_count = doc.page_count

    try:
        for page_idx, page in enumerate(doc):
            if page_idx > 0 and parts:
                parts.append("\n")
                cursor += 1

            page_rect = page.rect
            filled_rects: list[tuple[fitz.Rect, tuple[float, float, float]]] = []
            for drawing in page.get_drawings():
                fill_rgb = _normalize_fill_color(drawing.get("fill"))
                rect = drawing.get("rect")
                if fill_rgb is not None and rect is not None:
                    filled_rects.append((fitz.Rect(rect), fill_rgb))

            # Include clip-free text so off-page spans are still captured.
            page_dict = page.get_text("dict", clip=fitz.INFINITE_RECT())
            ordered_blocks = _order_pdf_blocks(page_dict.get("blocks", []), page_rect.width)

            for block in ordered_blocks:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        raw_text = span.get("text", "")
                        if not raw_text:
                            continue
                        cleaned, zw_c, ctrl_c = _strip_invisible_chars(raw_text)
                        total_zw += zw_c
                        total_ctrl += ctrl_c
                        if not cleaned:
                            continue

                        bbox = fitz.Rect(span["bbox"])
                        size = float(span.get("size", 10.0))
                        fg_rgb = _srgb_int_to_rgb(int(span.get("color", 0)))
                        bg_rgb = _background_at_bbox(bbox, filled_rects)
                        contrast = _contrast_ratio(fg_rgb, bg_rgb)

                        hidden = False
                        reason: str | None = None
                        expanded_page = fitz.Rect(
                            page_rect.x0 - OFF_PAGE_TOLERANCE_PT,
                            page_rect.y0 - OFF_PAGE_TOLERANCE_PT,
                            page_rect.x1 + OFF_PAGE_TOLERANCE_PT,
                            page_rect.y1 + OFF_PAGE_TOLERANCE_PT,
                        )
                        if span.get("render_mode") == 3:
                            hidden = True
                            reason = "invisible_render_mode"
                        elif not bbox.intersects(expanded_page):
                            hidden = True
                            reason = "off_page"
                        elif size < MIN_FONT_SIZE_PT:
                            hidden = True
                            reason = "tiny"
                        elif contrast < MIN_CONTRAST_RATIO:
                            hidden = True
                            reason = "same_as_background"

                        start = cursor
                        parts.append(cleaned)
                        cursor += len(cleaned)
                        spans.append(
                            FormatSpan(start=start, end=cursor, hidden=hidden, reason=reason)
                        )
                    parts.append("\n")
                    cursor += 1
    finally:
        doc.close()

    return "".join(parts).rstrip("\n"), spans, page_count, total_zw, total_ctrl


def _run_is_vanish(run_element: object) -> bool:
    """Return True if a DOCX run has w:vanish enabled."""
    r_pr = getattr(run_element, "find", lambda *_: None)(qn("w:rPr"))
    if r_pr is None:
        return False
    vanish = r_pr.find(qn("w:vanish"))
    if vanish is None:
        return False
    val = vanish.get(qn("w:val"))
    return val is None or val.lower() not in {"0", "false", "off"}


def _shading_fill_rgb(element: object) -> tuple[float, float, float] | None:
    """Extract w:shd fill RGB from a run or paragraph XML element, if present."""
    if element is None:
        return None
    shd = element.find(qn("w:shd"))
    if shd is None:
        return None
    return _hex_to_rgb(shd.get(qn("w:fill")))


def _extract_docx(
    data: bytes,
) -> tuple[str, list[FormatSpan], int, int, int]:
    """Extract text and FormatSpans from DOCX bytes."""
    try:
        doc = Document(BytesIO(data))
    except Exception as exc:
        raise IngestError(f"Failed to open DOCX: {exc}") from exc

    parts: list[str] = []
    spans: list[FormatSpan] = []
    cursor = 0
    total_zw = 0
    total_ctrl = 0

    def _process_paragraph(paragraph: object) -> None:
        nonlocal cursor, total_zw, total_ctrl
        p_pr = paragraph._p.find(qn("w:pPr"))
        para_bg = _shading_fill_rgb(p_pr) or (1.0, 1.0, 1.0)
        for run in paragraph.runs:
            raw_text = run.text
            if not raw_text:
                continue
            cleaned, zw_c, ctrl_c = _strip_invisible_chars(raw_text)
            total_zw += zw_c
            total_ctrl += ctrl_c
            if not cleaned:
                continue

            hidden = False
            reason: str | None = None

            if _run_is_vanish(run._r):
                hidden = True
                reason = "vanish"
            elif run.font.size is not None and run.font.size.pt < MIN_FONT_SIZE_PT:
                hidden = True
                reason = "tiny"
            else:
                r_pr = run._r.find(qn("w:rPr"))
                bg_rgb = _shading_fill_rgb(r_pr) or para_bg
                fg_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
                if run.font.color is not None and run.font.color.rgb is not None:
                    parsed = _hex_to_rgb(str(run.font.color.rgb))
                    if parsed is not None:
                        fg_rgb = parsed
                if _contrast_ratio(fg_rgb, bg_rgb) < MIN_CONTRAST_RATIO:
                    hidden = True
                    reason = "same_as_background"

            start = cursor
            parts.append(cleaned)
            cursor += len(cleaned)
            spans.append(FormatSpan(start=start, end=cursor, hidden=hidden, reason=reason))
        parts.append("\n")
        cursor += 1

    for para in doc.paragraphs:
        _process_paragraph(para)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    _process_paragraph(para)

    return "".join(parts).rstrip("\n"), spans, 1, total_zw, total_ctrl


def _extract_txt(data: bytes) -> tuple[str, list[FormatSpan], int, int, int]:
    """Extract sanitized text from UTF-8 TXT bytes."""
    raw = data.decode("utf-8", errors="replace")
    cleaned, zw_c, ctrl_c = _strip_invisible_chars(raw)
    spans = [FormatSpan(start=0, end=len(cleaned), hidden=False)] if cleaned else []
    return cleaned, spans, 1, zw_c, ctrl_c


def _remove_hidden_spans(source_text: str, format_spans: list[FormatSpan]) -> str:
    """Return source_text with all hidden FormatSpans removed."""
    hidden = sorted(
        ((s.start, s.end) for s in format_spans if s.hidden and s.end > s.start),
        key=lambda pair: pair[0],
    )
    if not hidden:
        return source_text
    chunks: list[str] = []
    pos = 0
    for start, end in hidden:
        if start > pos:
            chunks.append(source_text[pos:start])
        pos = max(pos, end)
    if pos < len(source_text):
        chunks.append(source_text[pos:])
    return "".join(chunks)


def _detect_candidate_name(visible_text: str) -> str | None:
    """Best-effort detection of a candidate name from the first non-empty line."""
    for line in visible_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) > 40 or "@" in stripped or any(ch.isdigit() for ch in stripped):
            return None
        words = stripped.split()
        if not (2 <= len(words) <= 3):
            return None
        if any(w.lower().strip(".,:") in _NON_NAME_WORDS for w in words):
            return None
        if _NAME_LINE_RE.match(stripped):
            return stripped
        return None
    return None


def _redact_pii(
    text: str, candidate_name: str | None
) -> tuple[str, dict[str, int]]:
    """Deterministically redact emails, phones, addresses, URLs, and detected name."""
    counts: dict[str, int] = {}

    text, email_n = EMAIL_RE.subn("[EMAIL]", text)
    if email_n:
        counts["email"] = email_n

    text, phone_n = PHONE_RE.subn("[PHONE]", text)
    if phone_n:
        counts["phone"] = phone_n

    text, url_n = URL_RE.subn("[URL]", text)
    if url_n:
        counts["url"] = url_n

    text, addr_n = ADDRESS_RE.subn("[ADDRESS]", text)
    if addr_n:
        counts["address"] = addr_n

    if candidate_name:
        name_re = re.compile(re.escape(candidate_name))
        text, name_n = name_re.subn("[NAME]", text)
        if name_n:
            counts["name"] = name_n

    return text, counts


def ingest_file(
    file_path: str | Path,
    *,
    llm_max_chars: int = DEFAULT_LLM_MAX_CHARS,
) -> IngestResult:
    """Ingest and sanitize a resume file (PDF, DOCX, or TXT).

    Input:
        file_path: Path to the resume file (<= 10 MB, PDF <= 10 pages).
        llm_max_chars: Character truncation limit for `llm_text`.

    Output:
        IngestResult containing `source_text`, redacted `llm_text`, `format_spans`,
        `flags`, `file_type`, `page_count`, `redaction_counts`, and optional
        best-effort `candidate_name`.

    Failure behavior:
        Raises `IngestError` for unsupported extensions, invalid magic bytes,
        oversized files, page-limit violations, or unreadable documents.
        Never logs resume text or PII.
    """
    path = Path(file_path)
    if not path.is_file():
        raise IngestError(f"File not found: {path.name}")
    data = path.read_bytes()
    file_type = _validate_file(path, data)

    if file_type == "pdf":
        source_text, format_spans, page_count, zw_c, ctrl_c = _extract_pdf(data)
    elif file_type == "docx":
        source_text, format_spans, page_count, zw_c, ctrl_c = _extract_docx(data)
    else:
        source_text, format_spans, page_count, zw_c, ctrl_c = _extract_txt(data)

    flags: list[Flag] = []
    if zw_c > 0 or ctrl_c > 0:
        flags.append(
            Flag(
                id="ZERO_WIDTH_CHARS",
                severity="warning",
                points=0.0,
                message=(
                    f"Removed {zw_c} zero-width and {ctrl_c} control character(s) "
                    "during sanitization."
                ),
            )
        )

    visible_text = _remove_hidden_spans(source_text, format_spans)
    candidate_name = _detect_candidate_name(visible_text)
    redacted_text, redaction_counts = _redact_pii(visible_text, candidate_name)
    llm_text = redacted_text[:llm_max_chars]

    hidden_count = sum(1 for s in format_spans if s.hidden)
    logger.info(
        "ingested file_type=%s pages=%d hidden_spans=%d redactions=%s",
        file_type,
        page_count,
        hidden_count,
        redaction_counts,
    )

    return IngestResult(
        source_text=source_text,
        llm_text=llm_text,
        format_spans=format_spans,
        flags=flags,
        file_type=file_type,
        page_count=page_count,
        redaction_counts=redaction_counts,
        candidate_name=candidate_name,
    )
