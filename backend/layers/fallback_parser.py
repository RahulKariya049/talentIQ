"""L2f Fallback Parser: minimal deterministic rule-based resume extraction."""

from __future__ import annotations

import re

from backend.schemas import (
    ExtractedBullet,
    ExtractedCert,
    ExtractedEducation,
    ExtractedOSS,
    ExtractedProject,
    ExtractedRole,
    ExtractedSkill,
    Extraction,
)

_SECTION_HEADINGS: dict[str, str] = {
    "summary": "summary",
    "profile": "summary",
    "objective": "summary",
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "technologies": "skills",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment": "experience",
    "projects": "projects",
    "personal projects": "projects",
    "selected projects": "projects",
    "education": "education",
    "certifications": "certifications",
    "certificates": "certifications",
    "open source": "open_source",
    "open-source": "open_source",
}

_DATE_RANGE_RE = re.compile(
    r"(?P<start>(?:19|20)\d{2}(?:[-/]\d{1,2})?|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(?:19|20)\d{2})"
    r"\s*(?:-|–|—|to)\s*"
    r"(?P<end>present|current|now|(?:19|20)\d{2}(?:[-/]\d{1,2})?|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(?:19|20)\d{2})",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*(?:[-*•▪◦]|\d+[.)])\s+(.+)$")
_SKILL_SPLIT_RE = re.compile(r"[,|;•]+")
_CATEGORY_PREFIX_RE = re.compile(r"^[A-Za-z &/]+:\s*")
_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)


def _match_heading(line: str) -> str | None:
    cleaned = line.strip().rstrip(":").lower()
    return _SECTION_HEADINGS.get(cleaned)


def _split_skills(line: str) -> list[str]:
    without_cat = _CATEGORY_PREFIX_RE.sub("", line.strip())
    items = [part.strip() for part in _SKILL_SPLIT_RE.split(without_cat)]
    return [item for item in items if item and len(item) <= 50]


def parse_fallback(source_text: str) -> Extraction:
    """Parse resume text deterministically using headings, date regex, and splitting.

    Input:
        source_text: Sanitized resume text from L0.

    Output:
        Extraction populated on a best-effort basis with verbatim line quotes.
        Callers must mark the resume status as "degraded".

    Failure behavior:
        Never raises; returns an empty Extraction if text has no recognizable sections.
    """
    sections: dict[str, list[str]] = {}
    current: str | None = None

    for raw_line in source_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        heading = _match_heading(stripped)
        if heading is not None:
            current = heading
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections.setdefault(current, []).append(stripped)

    skills_listed: list[ExtractedSkill] = []
    for line in sections.get("skills", []):
        for skill in _split_skills(line):
            skills_listed.append(ExtractedSkill(text=skill, quote=line))

    roles: list[ExtractedRole] = []
    active_role: ExtractedRole | None = None
    for line in sections.get("experience", []):
        bullet_match = _BULLET_RE.match(line)
        if bullet_match and active_role is not None:
            active_role.bullets.append(ExtractedBullet(quote=line, tools=[]))
            continue
        date_match = _DATE_RANGE_RE.search(line)
        if date_match or active_role is None:
            start = date_match.group("start") if date_match else None
            end = date_match.group("end").lower() if date_match else None
            header_prefix = line.split("(")[0].strip()
            parts = [p.strip() for p in re.split(r"\s+[-|–—]\s+", header_prefix, maxsplit=1)]
            company = parts[0] if parts else None
            title = parts[1] if len(parts) > 1 else None
            active_role = ExtractedRole(
                company=company,
                title=title,
                start=start,
                end=end,
                employment_type="unknown",
                header_quote=line,
                bullets=[],
            )
            roles.append(active_role)
        else:
            active_role.bullets.append(ExtractedBullet(quote=line, tools=[]))

    projects: list[ExtractedProject] = []
    active_proj: ExtractedProject | None = None
    for line in sections.get("projects", []):
        bullet_match = _BULLET_RE.match(line)
        if bullet_match and active_proj is not None:
            active_proj.bullets.append(ExtractedBullet(quote=line, tools=[]))
        else:
            active_proj = ExtractedProject(name=line[:80], tech_stack=[], header_quote=line)
            projects.append(active_proj)

    education = [
        ExtractedEducation(institution=line, quote=line)
        for line in sections.get("education", [])
    ]
    certifications = [
        ExtractedCert(name=line, quote=line)
        for line in sections.get("certifications", [])
    ]
    open_source = [
        ExtractedOSS(project=None, claim=line, quote=line)
        for line in sections.get("open_source", [])
    ]
    links = sorted(set(_URL_RE.findall(source_text)))

    return Extraction(
        skills_listed=skills_listed,
        roles=roles,
        projects=projects,
        education=education,
        certifications=certifications,
        open_source=open_source,
        links=links,
    )
