# TalentIQ

An LLM-assisted, deterministic-scoring resume shortlisting pipeline for tech-centric roles.
Each non-blocked resume is read by one cached, schema-validated LLM call that extracts facts
with verbatim quotes; normalization, proof checks, flags, and scoring are deterministic code.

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

Run a single resume through L0-L4 using the deterministic fallback parser (`LLM_MODE=off`):

```bash
python -m backend.cli extract tests/fixtures/normal_resume.pdf --llm-mode off
```

Expected output (abbreviated JSON):

```text
"status": "degraded", "source": "fallback", "tier_counts": {"alias": 5, ...}
```

Score and rank a directory of resumes against a job description:

```bash
python -m backend.cli score tests/fixtures path/to/jd.txt --llm-mode off
```

Expected output:

```text
1     normal_resume.pdf             71.62 Strong    degraded  skill_fit=+54, experience=+17.62, oss=+0
2     dark_bg_resume.pdf            54.71 Possible  degraded  skill_fit=+38.82, experience=+15.89, oss=+0
```

> **Note:** The rule-based fallback parser (`backend/layers/fallback_parser.py`) is expected
> to be weaker on creative or non-standard layouts.

Configure LLM settings in `.env` (copy from `example.env`): `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, and `LLM_MODE` (`live` | `cache_only` | `off`).

Launch the API + single-page dashboard on `http://127.0.0.1:8000`:

```bash
python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

Expected output:

```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Run tests (offline, fake LLM):

```bash
pytest -q
```

Expected output:

```text
27 passed in 1.84s
```

Optional lint check:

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
| L4 Verifier (`backend/layers/verifier.py`, `backend/config.py`) | Yes | `pytest tests/unit/test_verifier.py` |
| L5 Signals (`backend/layers/signals.py`, `data/companies.json`, `data/oss_projects.json`, `docs/company_tiers.md`) | Yes | `pytest tests/unit/test_evaluator.py` |
| L6 JD Analyzer (`backend/layers/jd_analyzer.py`) | Yes | `pytest tests/unit/test_evaluator.py` |
| L7 Final Evaluator (`backend/layers/evaluator.py`) | Yes | `pytest tests/unit/test_evaluator.py` or `python -m backend.cli score <dir> <jd.txt> --llm-mode off` |
| API & Dashboard (`backend/api/`, `backend/db.py`, `backend/orchestrator.py`, `frontend/index.html`) | Yes | `python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000` or `pytest -q` |
| Evaluation Suites (`evals/`) | No | — |
