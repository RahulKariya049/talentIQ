# TalentIQ

TalentIQ is a multi-agent resume screening application that extracts structured candidate profiles, normalizes skills, and ranks candidates against a job description in an interactive web dashboard.

> For a beginner-friendly, file-by-file technical explanation and production roadmap, see `EXPLANATION.md` locally.

## Features

- Upload up to 20 resumes (`.pdf`, `.docx`, `.txt`)
- 3-stage AI pipeline: **Parser** → **Normalizer** → **Matcher**
- **Plug-and-play LLM support** (any OpenAI-compatible API): Google Gemini Flash, GroqCloud, local Ollama, OpenRouter, or custom endpoints
- Built-in **rate limiting & `429` retry backoff** (`LLM_RPM`) so batch runs don't exhaust free-tier quotas
- Hybrid skill normalization using `data/taxonomy.json` + LLM fallback
- Interactive dashboard with match scores, grades, skill gaps, upskilling suggestions, and Chart.js charts
- Local persistence in SQLite (`talentiq.db`)

## Project Structure

```text
talentIQ/
├── api.py                 # FastAPI application and API routes
├── run.py                 # Local development server
├── orchestrator.py        # 3-stage resume processing and ranking pipeline
├── agents/
│   ├── llm.py             # Minimal OpenAI-compatible client, rate limiter, and .env loader
│   ├── parser.py          # Resume text extraction and structured JSON parsing
│   ├── normalizer.py      # Skill normalization (taxonomy + LLM fallback)
│   └── matcher.py         # Candidate-job matching and scoring
├── data/
│   └── taxonomy.json      # Canonical skills, aliases, and hierarchy
├── frontend/
│   └── index.html         # Upload form, provider quick-fill, and results dashboard
├── example.env            # Sample environment configuration
├── .gitignore
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configuring an LLM Provider (Groq / Gemini Flash / Ollama)

Copy `example.env` to `.env` (loaded automatically on startup) and uncomment your chosen provider:

```bash
cp example.env .env
```

### Google Gemini Flash (Free Tier)

```env
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-2.5-flash
LLM_API_KEY=AIza_your_gemini_api_key
LLM_RPM=10
```

### GroqCloud (Free Tier)

```env
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=gsk_your_groq_api_key
LLM_RPM=10
```

### Local Ollama (No API Key Required)

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2
LLM_API_KEY=local
LLM_RPM=0
```

- **Rate Limiting:** `LLM_RPM=10` (default) paces requests at 1 call every 6 seconds to stay within free-tier per-minute limits, and automatically retries `429` errors (`5s`, `15s`, `30s`).
- You can also override `Base URL`, `Model`, and `API Key` directly in the web UI.

## Run

```bash
python run.py
```

Open **<http://127.0.0.1:8000>**.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Service health check |
| `GET` | `/api/v1/skills/taxonomy` | Retrieve the skill taxonomy |
| `POST` | `/api/v1/parse` | Analyze a single resume |
| `POST` | `/api/v1/parse/batch` | Analyze up to 20 resumes |
| `GET` | `/api/v1/jobs/{job_id}/candidates` | Retrieve saved candidates for a job |
