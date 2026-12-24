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

Run tests (offline, no LLM calls):

```bash
pytest
```

Expected output:

```text
7 passed in 0.24s
```

Optional lint check on v2 code:

```bash
ruff check talentiq tests
```

Expected output:

```text
All checks passed!
```

## Status

| Layer / Module | Implemented | How to run |
|---|---|---|
| M0 Skeleton (`talentiq/schemas.py`, `config/scoring.yaml`, `tests/test_smoke.py`) | Yes | `pytest` |
| L0 Ingest & Sanitize (`talentiq/layers/ingest.py`) | Yes | `pytest tests/unit/test_ingest_gate.py` |
| L1 Integrity Gate (`talentiq/layers/gate.py`, `data/integrity_patterns.yaml`) | Yes | `pytest tests/unit/test_ingest_gate.py` |
| L2 Extractor, Validator & Fallback (`talentiq/layers/extractor.py`, `validator.py`, `fallback_parser.py`) | No | — |
| L3 Skill Normalizer (`talentiq/layers/normalizer.py`) | No | — |
| L4 Verifier (`talentiq/layers/verifier.py`) | No | — |
| L5 Signals (`talentiq/layers/signals.py`) | No | — |
| L6 JD Analyzer (`talentiq/layers/jd_analyzer.py`) | No | — |
| L7 Final Evaluator (`talentiq/layers/evaluator.py`) | No | — |
| API & Dashboard (`talentiq/api/`, `frontend/index.html`) | No | — |
| Evaluation Suites (`evals/`) | No | — |
