# Architecture: TalentIQ v2

TalentIQ v2 is an **LLM-assisted, deterministic-scoring pipeline** for shortlisting
candidates on tech-centric roles.

Each non-blocked resume is read by **one cached, schema-validated LLM call** that extracts
facts and verbatim quotes. Everything downstream — normalization, proof checks, flags, and
scoring — is deterministic code.

## Pipeline Overview

```mermaid
flowchart TD
    In["JD + Resume Batch (30-100 files)"] --> API["API (FastAPI) & Orchestrator"]
    API --> L0["L0 Ingest & Sanitize (deterministic)"]
    L0 --> L1["L1 Integrity Gate (deterministic)"]
    L1 -- "critical flag" --> Blocked["BLOCKED Lane (excluded from ranking; recruiter can override)"]
    L1 -- "ok" --> L2["L2 Extractor (single cached LLM call)"]
    L2 --> L2v["L2v Validator (schema + quote grounding)"]
    L2 -. "LLM off / failed twice" .-> L2f["L2f Fallback Parser (deterministic)"]
    L2v --> L3["L3 Skill Normalizer (alias -> fuzzy -> local embeddings)"]
    L2f --> L3
    L3 --> L4["L4 Verifier (proof levels 0-3 + penalty flags)"]
    L4 --> L5["L5 Signals (company tier, OSS, tenure, recency)"]
    In --> L6["L6 JD Analyzer (recruiter edits requirements)"]
    L5 --> L7["L7 Final Evaluator (pure function)"]
    L6 --> L7
    L7 --> Out["Ranked Shortlist + Itemized Breakdown"]
```

## Layer Summary

| Layer | Responsibility | Method | LLM? |
|---|---|---|---|
| **L0 Ingest & Sanitize** | Validate file type/size/pages, extract text & formatting spans, strip zero-width chars, redact PII (`llm_text`) | PyMuPDF, python-docx, regex | No |
| **L1 Integrity Gate** | Detect ATS/AI instructions & hidden skill keyword blocks (`BLOCKED`); warn on benign hidden text | Pattern YAML, taxonomy, contrast/size checks | No |
| **L2 Extractor** | Extract structured facts + verbatim quotes from `llm_text` (one resume per call, temperature 0, disk-cached) | OpenAI-compatible API | **Yes (only here)** |
| **L2v Validator** | Validate strict Pydantic schema; verify quotes exist in `source_text`; drop ungrounded claims | Pydantic v2, rapidfuzz | No |
| **L2f Fallback Parser** | Minimal rule-based parser when `LLM_MODE=off`, provider fails, or validation fails twice (`degraded`) | Headings, date regex, splitting | No |
| **L3 Skill Normalizer** | Map raw skills to canonical taxonomy IDs; unresolved terms logged to `emerging_skills` (not scored) | Alias dict, rapidfuzz, `all-MiniLM-L6-v2` | No |
| **L4 Verifier** | Compute proof levels (0 = filler → 3 = demonstrated) and penalty flags with evidence | Rule-based claim-to-evidence linking | No |
| **L5 Signals** | Compute company tier, open-source signals, tenure, and recency | Lookup tables, date arithmetic | No |
| **L6 JD Analyzer** | Split JD into required/preferred/must-have/ignore requirements (editable by recruiter) | Cue words + L3 taxonomy matching | No |
| **L7 Final Evaluator** | Pure function: `score(features, jd_requirements, config) -> ScoreResult` | Deterministic formula (`config/scoring.yaml`) | **Never** |

## Design Principles

1. **One LLM call per resume (L2 only):** The LLM states *facts with verbatim quotes*. It never produces scores, flags, blocks, tiers, rankings, or taxonomy IDs.
2. **Determinism downstream of cache:** Same extraction + same config = identical score. LLM responses are cached on disk (`cache/llm/`) keyed by model, prompt version, schema version, and `llm_text`.
3. **Identity-blind scoring by construction:** `CandidateFeatures` passed to L7 contains no name, email, phone, photo, gender cue, or age.
4. **Privacy toward the LLM provider:** Emails, phone numbers, street addresses, URLs, and best-effort detected names are redacted before calling the LLM. Hidden spans are stripped from `llm_text`.
5. **Explainable, additive scores:** Every score is the sum of itemized contributions and penalties (capped), each linked to verbatim evidence in the resume. The breakdown adds up to the final score exactly.
6. **Failure isolation:** One bad file or failed LLM call never fails the batch. Each resume carries a status: `ok | degraded | failed | blocked`.
7. **Local, simple infrastructure:** SQLite file + in-process thread pool + local CPU embeddings + on-disk cache. No login, Redis, Postgres, or vector DB.

## Storage & Config

- `config/scoring.yaml` — scoring weights, proof multipliers, penalty caps, and tier thresholds.
- `data/integrity_patterns.yaml` — regex rules for ATS manipulation and hidden keyword blocks.
- `data/taxonomy.json` — canonical skill IDs and aliases.
- `cache/` — gitignored on-disk cache for LLM responses and embeddings.
- SQLite (planned at M6) — stores batches, JD requirements, candidate features, results, overrides, emerging skills, and stage timings.
