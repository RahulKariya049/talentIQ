# TalentIQ v2

An LLM-assisted, deterministic-scoring resume shortlisting pipeline for tech-centric roles.
Each non-blocked resume is read by one cached, schema-validated LLM call that extracts facts
with verbatim quotes; normalization, proof checks, flags, and scoring are deterministic code.

> **Note:** v1 modules (`api.py`, `run.py`, `orchestrator.py`, `agents/`) remain in place until
> v2 reaches parity at M6.

## Run it

First-time setup:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Generate the synthetic M1 PDF fixtures:

```bash
python tests/fixtures/make_fixtures.py
```

Expected output:

```text
Generated 3 synthetic PDF fixtures in /.../tests/fixtures
```

Run a single resume through L0-L3 using the deterministic fallback parser (`LLM_MODE=off`):

```bash
python -m backend.cli extract tests/fixtures/normal_resume.pdf --llm-mode off
```

Expected output (abbreviated JSON):

```text
"status": "degraded", "source": "fallback", "tier_counts": {"alias": 5, ...}
```

> **Note:** The rule-based fallback parser (`backend/layers/fallback_parser.py`) is expected
> to be weaker on creative or non-standard layouts.

Run tests (offline, fake LLM):

```bash
pytest
```

Expected output:

```text
18 passed in 0.84s
```

Optional lint check on v2 code:

```bash
ruff check backend tests
```

Expected output:

```text
All checks passed!
```

## Status

| Layer / Module | Implemented | How to run |
|---|---|---|
| M0 Skeleton (`backend/schemas.py`, `config/scoring.yaml`, `tests/test_smoke.py`) | Yes | `pytest` |
| L0 Ingest & Sanitize (`backend/layers/ingest.py`) | Yes | `pytest tests/unit/test_ingest_gate.py` |
| L1 Integrity Gate (`backend/layers/gate.py`, `data/integrity_patterns.yaml`) | Yes | `pytest tests/unit/test_ingest_gate.py` |
| L2 Extractor, Validator, Fallback & Cache (`backend/layers/extractor.py`, `validator.py`, `fallback_parser.py`, `backend/llm/`) | Yes | `pytest tests/unit/test_extractor.py` or `python -m backend.cli extract <file> --llm-mode off` |
| L3 Skill Normalizer (`backend/layers/normalizer.py`, `data/taxonomy.json`) | Yes | `pytest tests/unit/test_normalizer.py` |
| L4 Verifier (`backend/layers/verifier.py`) | No | — |
| L5 Signals (`backend/layers/signals.py`) | No | — |
| L6 JD Analyzer (`backend/layers/jd_analyzer.py`) | No | — |
| L7 Final Evaluator (`backend/layers/evaluator.py`) | No | — |
| API & Dashboard (`backend/api/`, `frontend/index.html`) | No | — |
| Evaluation Suites (`evals/`) | No | — |
