"""L3 Skill Normalizer: deterministic, local tiered normalization with zero LLM calls."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

from backend.schemas import Extraction

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TAXONOMY_PATH = REPO_ROOT / "data" / "taxonomy.json"
DEFAULT_FUZZY_THRESHOLD = 90.0
DEFAULT_EMBEDDING_THRESHOLD = 0.78

ResolutionTier = Literal["alias", "fuzzy", "embedding", "unresolved"]

_WHITESPACE_RE = re.compile(r"\s+")

# Context rules for ambiguous short/polysemous skill terms.
# Each entry maps a canonical_id to (positive_cues, negative_cues).
_AMBIGUOUS_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "go": (
        (
            "golang",
            "go lang",
            "api",
            "backend",
            "microservice",
            "service",
            "grpc",
            "gin",
            "echo",
            "fiber",
            "goroutine",
            "concurrency",
            "docker",
            "kubernetes",
            "python",
            "rust",
            "java",
            "built",
            "developed",
            "wrote",
            "implemented",
            "engineer",
        ),
        (
            "go live",
            "go to",
            "go-to-market",
            "go through",
            "go ahead",
            "on the go",
            "go beyond",
            "go viral",
        ),
    ),
    "r": (
        (
            "rstudio",
            "r studio",
            "ggplot",
            "dplyr",
            "tidyverse",
            "shiny",
            "cran",
            "statist",
            "regression",
            "biostat",
            "data",
            "python",
            "sql",
            "pandas",
            "notebook",
            "analytics",
            "model",
        ),
        ("r&d", "r and d", "r.e."),
    ),
    "c": (
        (
            "gcc",
            "clang",
            "embedded",
            "kernel",
            "firmware",
            "linux",
            "pointer",
            "memory",
            "c++",
            "posix",
            "rtos",
            "makefile",
            "compiler",
            "systems",
        ),
        ("c-suite", "c level", "c-level", "series c", "grade c"),
    ),
    "swift": (
        (
            "ios",
            "xcode",
            "swiftui",
            "uikit",
            "macos",
            "cocoa",
            "apple",
            "objective-c",
            "mobile",
            "app store",
            "combine",
        ),
        ("swift response", "swift delivery", "swift action", "taylor swift"),
    ),
    "spring_boot": (
        (
            "spring boot",
            "springboot",
            "java",
            "maven",
            "gradle",
            "hibernate",
            "jpa",
            "microservice",
            "rest",
            "mvc",
            "api",
            "framework",
            "backend",
            "kotlin",
        ),
        (
            "spring 20",
            "spring semester",
            "spring internship",
            "spring cohort",
            "spring term",
            "spring break",
        ),
    ),
    "rust": (
        (
            "cargo",
            "crates",
            "tokio",
            "webassembly",
            "wasm",
            "systems",
            "memory safety",
            "compiler",
            "c++",
            "backend",
            "cli",
            "async",
            "ownership",
        ),
        ("rust removal", "rust prevention", "anti-rust", "rust proof"),
    ),
}


def _normalize_key(text: str) -> str:
    """Lowercase, strip, and collapse internal whitespace for exact/alias lookup."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def _slugify(label: str) -> str:
    """Convert a legacy canonical skill label into a stable snake_case id."""
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return slug or label.strip().lower()


class TaxonomyEntry(BaseModel):
    """Single canonical skill entry in data/taxonomy.json."""

    id: str
    label: str
    aliases: list[str] = Field(default_factory=list)
    parents: list[str] = Field(default_factory=list)
    category: str = "other"
    first_release_year: int | None = None


class Taxonomy:
    """In-memory skill taxonomy supporting exact/alias lookup and hierarchy queries."""

    def __init__(self, entries: list[TaxonomyEntry]) -> None:
        self.entries: list[TaxonomyEntry] = entries
        self._by_id: dict[str, TaxonomyEntry] = {e.id: e for e in entries}
        self._alias_to_id: dict[str, str] = {}
        self._fuzzy_choices: list[str] = []
        self._children: dict[str, list[str]] = {e.id: [] for e in entries}

        for entry in entries:
            for term in [entry.label, entry.id.replace("_", " "), *entry.aliases]:
                key = _normalize_key(term)
                if not key:
                    continue
                self._alias_to_id.setdefault(key, entry.id)
                if len(key) > 3:
                    self._fuzzy_choices.append(key)
            for parent_id in entry.parents:
                self._children.setdefault(parent_id, []).append(entry.id)

        # Deduplicate while preserving deterministic order.
        self._fuzzy_choices = sorted(set(self._fuzzy_choices))

    @classmethod
    def from_json(cls, path: Path | None = None) -> Taxonomy:
        """Load taxonomy from JSON (supports v2 `skills` list or v1 `canonical_skills`)."""
        t_path = path or DEFAULT_TAXONOMY_PATH
        raw = json.loads(t_path.read_text(encoding="utf-8"))
        entries: list[TaxonomyEntry] = []

        if "skills" in raw:
            entries = [TaxonomyEntry.model_validate(item) for item in raw["skills"]]
        else:
            for label, aliases in raw.get("canonical_skills", {}).items():
                entries.append(
                    TaxonomyEntry(
                        id=_slugify(label),
                        label=label,
                        aliases=list(aliases),
                    )
                )
        return cls(entries)

    def get(self, canonical_id: str) -> TaxonomyEntry | None:
        return self._by_id.get(canonical_id)

    def lookup_alias(self, normalized_term: str) -> str | None:
        return self._alias_to_id.get(normalized_term)

    def fuzzy_choices(self) -> list[str]:
        return self._fuzzy_choices

    def parents_of(self, canonical_id: str) -> list[str]:
        entry = self._by_id.get(canonical_id)
        return list(entry.parents) if entry else []

    def children_of(self, canonical_id: str) -> list[str]:
        return list(self._children.get(canonical_id, []))

    def siblings_of(self, canonical_id: str) -> list[str]:
        siblings: set[str] = set()
        for parent_id in self.parents_of(canonical_id):
            for child_id in self.children_of(parent_id):
                if child_id != canonical_id:
                    siblings.add(child_id)
        return sorted(siblings)


class EmbeddingBackend(Protocol):
    """Protocol for local embedding backends (no network/LLM)."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class LocalEmbeddingBackend:
    """Optional lazy loader for sentence-transformers (`all-MiniLM-L6-v2`)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: object | None = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(texts, normalize_embeddings=True)  # type: ignore[attr-defined]
        return np.asarray(vectors, dtype=np.float32)


class NormalizedSkill(BaseModel):
    """Single skill normalization decision with explicit resolution tier."""

    raw: str
    canonical_id: str | None = None
    label: str | None = None
    tier: ResolutionTier
    confidence: float = Field(ge=0.0, le=1.0)
    section: str = "unknown"
    quote: str = ""
    ambiguous_disambiguated: bool = False
    note: str | None = None


class EmergingSkill(BaseModel):
    """Unresolved skill term logged for owner taxonomy review (never scored)."""

    raw: str
    normalized: str
    count: int = 1
    section: str = "unknown"
    context_quote: str = ""


class NormalizationResult(BaseModel):
    """Output contract of L3 Skill Normalizer."""

    skills: list[NormalizedSkill] = Field(default_factory=list)
    emerging_skills: list[EmergingSkill] = Field(default_factory=list)
    tier_counts: dict[str, int] = Field(default_factory=dict)


def _check_ambiguous_context(
    canonical_id: str,
    raw_norm: str,
    context: str,
    in_skills_section: bool,
) -> tuple[bool, bool]:
    """Disambiguate polysemous skill names using simple deterministic context cues.

    Returns:
        (accepted, was_ambiguous_checked)
    """
    if canonical_id not in _AMBIGUOUS_RULES:
        return True, False

    # Unambiguous explicit aliases (e.g. "golang", "spring boot", "rstudio") pass immediately.
    if raw_norm in {"golang", "go lang", "spring boot", "springboot", "spring framework", "rstudio", "r studio", "swiftui", "rustlang"}:
        return True, False

    # Only run context guard when the raw string itself is one of the ambiguous short forms.
    if raw_norm not in {"go", "r", "c", "swift", "spring", "rust"}:
        return True, False

    pos_cues, neg_cues = _AMBIGUOUS_RULES[canonical_id]
    ctx_lower = context.lower()

    if any(neg in ctx_lower for neg in neg_cues):
        return False, True

    if in_skills_section:
        return True, True

    if any(cue in ctx_lower for cue in pos_cues):
        return True, True

    return False, True


def _cosine_best_match(
    query_text: str,
    taxonomy: Taxonomy,
    embedder: EmbeddingBackend,
    label_matrix: np.ndarray | None,
) -> tuple[str | None, float]:
    """Compute cosine similarity between query_text and taxonomy labels."""
    labels = [e.label for e in taxonomy.entries]
    if not labels:
        return None, 0.0
    if label_matrix is None:
        raw_mat = np.asarray(embedder.encode(labels), dtype=np.float32)
        norms = np.linalg.norm(raw_mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        label_matrix = raw_mat / norms

    q_vec = np.asarray(embedder.encode([query_text]), dtype=np.float32)[0]
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0:
        return None, 0.0
    q_vec = q_vec / q_norm

    sims = label_matrix @ q_vec
    best_idx = int(np.argmax(sims))
    return taxonomy.entries[best_idx].id, float(sims[best_idx])


def normalize_skill(
    raw: str,
    *,
    section: str = "unknown",
    context: str = "",
    in_skills_section: bool = False,
    taxonomy: Taxonomy | None = None,
    embedder: EmbeddingBackend | None = None,
    label_matrix: np.ndarray | None = None,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
    embedding_threshold: float = DEFAULT_EMBEDDING_THRESHOLD,
) -> NormalizedSkill:
    """Resolve a single raw skill string through deterministic tiers 1-4.

    Tiers (never uses an LLM):
        1. `alias` — exact/alias dictionary lookup (with ambiguous-term context guard).
        2. `fuzzy` — rapidfuzz match >= `fuzzy_threshold` (terms > 3 chars).
        3. `embedding` — cosine nearest neighbor via `embedder` >= `embedding_threshold`.
        4. `unresolved` — not mapped; caller records in `emerging_skills` (not scored).
    """
    tax = taxonomy or Taxonomy.from_json()
    norm = _normalize_key(raw)
    if not norm:
        return NormalizedSkill(
            raw=raw,
            canonical_id=None,
            label=None,
            tier="unresolved",
            confidence=0.0,
            section=section,
            quote=context,
            note="empty_term",
        )

    # Tier 1: Exact / alias lookup.
    alias_id = tax.lookup_alias(norm)
    if alias_id is not None:
        accepted, checked = _check_ambiguous_context(
            alias_id, norm, context, in_skills_section
        )
        if accepted:
            entry = tax.get(alias_id)
            return NormalizedSkill(
                raw=raw,
                canonical_id=alias_id,
                label=entry.label if entry else alias_id,
                tier="alias",
                confidence=1.0,
                section=section,
                quote=context,
                ambiguous_disambiguated=checked,
            )
        # Rejected by ambiguous-term context guard; do not fall through to fuzzy/embedding.
        return NormalizedSkill(
            raw=raw,
            canonical_id=None,
            label=None,
            tier="unresolved",
            confidence=0.0,
            section=section,
            quote=context,
            ambiguous_disambiguated=True,
            note=f"rejected_ambiguous:{alias_id}",
        )

    # Tier 2: High-threshold fuzzy match (skip short tokens to avoid false positives).
    if len(norm) > 3:
        best = process.extractOne(
            norm,
            tax.fuzzy_choices(),
            scorer=fuzz.ratio,
            score_cutoff=fuzzy_threshold,
        )
        if best is not None:
            matched_alias, score, _ = best
            fuzzy_id = tax.lookup_alias(matched_alias)
            if fuzzy_id is not None:
                entry = tax.get(fuzzy_id)
                return NormalizedSkill(
                    raw=raw,
                    canonical_id=fuzzy_id,
                    label=entry.label if entry else fuzzy_id,
                    tier="fuzzy",
                    confidence=round(float(score) / 100.0, 4),
                    section=section,
                    quote=context,
                )

    # Tier 3: Optional local embedding nearest neighbor.
    if embedder is not None:
        emb_id, sim = _cosine_best_match(norm, tax, embedder, label_matrix)
        if emb_id is not None and sim >= embedding_threshold:
            entry = tax.get(emb_id)
            return NormalizedSkill(
                raw=raw,
                canonical_id=emb_id,
                label=entry.label if entry else emb_id,
                tier="embedding",
                confidence=round(min(max(sim, 0.0), 1.0), 4),
                section=section,
                quote=context,
            )

    # Tier 4: Unresolved -> logged as emerging skill (not scored).
    return NormalizedSkill(
        raw=raw,
        canonical_id=None,
        label=None,
        tier="unresolved",
        confidence=0.0,
        section=section,
        quote=context,
    )


def normalize_extraction(
    extraction: Extraction,
    *,
    taxonomy: Taxonomy | None = None,
    embedder: EmbeddingBackend | None = None,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
    embedding_threshold: float = DEFAULT_EMBEDDING_THRESHOLD,
) -> NormalizationResult:
    """Normalize all skills in an Extraction (`skills_listed`, bullet `tools`, project `tech_stack`).

    Input:
        extraction: Grounded Extraction output from L2/L2v/L2f.
        taxonomy: Optional preloaded `Taxonomy` (defaults to `data/taxonomy.json`).
        embedder: Optional local `EmbeddingBackend` for Tier 3 resolution.
        fuzzy_threshold: Minimum rapidfuzz ratio for Tier 2.
        embedding_threshold: Minimum cosine similarity for Tier 3.

    Output:
        NormalizationResult containing tier-logged `skills`, deduplicated
        `emerging_skills`, and `tier_counts`.

    Failure behavior:
        Deterministic and offline; never calls an LLM. Unresolved skills are
        returned in `emerging_skills` instead of raising.
    """
    tax = taxonomy or Taxonomy.from_json()

    label_matrix: np.ndarray | None = None
    if embedder is not None and tax.entries:
        raw_mat = np.asarray(
            embedder.encode([e.label for e in tax.entries]), dtype=np.float32
        )
        norms = np.linalg.norm(raw_mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        label_matrix = raw_mat / norms

    normalized: list[NormalizedSkill] = []
    emerging_map: dict[str, EmergingSkill] = {}
    tier_counts: dict[str, int] = {
        "alias": 0,
        "fuzzy": 0,
        "embedding": 0,
        "unresolved": 0,
    }

    def _record(
        raw: str,
        *,
        section: str,
        context: str,
        in_skills_section: bool,
    ) -> None:
        item = normalize_skill(
            raw,
            section=section,
            context=context,
            in_skills_section=in_skills_section,
            taxonomy=tax,
            embedder=embedder,
            label_matrix=label_matrix,
            fuzzy_threshold=fuzzy_threshold,
            embedding_threshold=embedding_threshold,
        )
        normalized.append(item)
        tier_counts[item.tier] = tier_counts.get(item.tier, 0) + 1
        if item.tier == "unresolved" and item.note is None:
            key = _normalize_key(raw)
            if key:
                if key in emerging_map:
                    emerging_map[key].count += 1
                else:
                    emerging_map[key] = EmergingSkill(
                        raw=raw.strip(),
                        normalized=key,
                        count=1,
                        section=section,
                        context_quote=context[:200],
                    )

    for skill in extraction.skills_listed:
        _record(skill.text, section="skills", context=skill.quote, in_skills_section=True)

    for r_idx, role in enumerate(extraction.roles):
        for b_idx, bullet in enumerate(role.bullets):
            for tool in bullet.tools:
                _record(
                    tool,
                    section=f"experience[{r_idx}].bullets[{b_idx}].tools",
                    context=bullet.quote,
                    in_skills_section=False,
                )

    for p_idx, proj in enumerate(extraction.projects):
        for tech in proj.tech_stack:
            _record(
                tech,
                section=f"projects[{p_idx}].tech_stack",
                context=proj.header_quote,
                in_skills_section=False,
            )
        for b_idx, bullet in enumerate(proj.bullets):
            for tool in bullet.tools:
                _record(
                    tool,
                    section=f"projects[{p_idx}].bullets[{b_idx}].tools",
                    context=bullet.quote,
                    in_skills_section=False,
                )

    logger.info("l3_normalized total=%d tiers=%s", len(normalized), tier_counts)

    return NormalizationResult(
        skills=normalized,
        emerging_skills=sorted(emerging_map.values(), key=lambda e: e.normalized),
        tier_counts=tier_counts,
    )


def save_emerging_skills(db_path: Path, emerging: list[EmergingSkill]) -> None:
    """Persist unresolved emerging skills into SQLite (`emerging_skills` table)."""
    if not emerging:
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS emerging_skills (
                normalized TEXT PRIMARY KEY,
                raw TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 1,
                last_section TEXT NOT NULL DEFAULT 'unknown'
            )
            """
        )
        for item in emerging:
            conn.execute(
                """
                INSERT INTO emerging_skills (normalized, raw, count, last_section)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(normalized) DO UPDATE SET
                    count = count + excluded.count,
                    last_section = excluded.last_section
                """,
                (item.normalized, item.raw, item.count, item.section),
            )
        conn.commit()
