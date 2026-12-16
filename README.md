# TalentIQ

TalentIQ is a multi-agent resume screening application that evaluates candidates against a job description and presents ranked results in an interactive web dashboard.

## Features

- Upload up to 20 PDF, DOCX, or TXT resumes
- Extract candidate details, experience, education, projects, and skills
- Normalize skills using a built-in taxonomy and Hugging Face
- Match candidates to job requirements with an AI-generated score
- Review matched skills, skill gaps, strengths, and upskilling suggestions
- Store jobs and candidate results locally in SQLite

## How It Works

The FastAPI backend runs a three-stage pipeline:

1. **Parser** extracts structured information from each resume.
2. **Normalizer** maps resume skills to canonical names.
3. **Matcher** compares the candidate profile with the job description and produces a fit assessment.

Results are ranked by match score and displayed by `frontend/index.html`.

## Technology

- Python 3.10+
- FastAPI and Uvicorn
- Hugging Face Inference API
- Meta Llama 3.3 70B Instruct
- PDF/DOCX text extraction
- SQLite
- HTML, CSS, and JavaScript

## Project Structure

```text
talentIQ/
├── api.py                 # FastAPI application and API routes
├── run.py                 # Local development server
├── orchestrator.py        # Resume processing pipeline
├── agents/
│   ├── parser.py          # Resume text extraction and parsing
│   ├── normalizer.py      # Skill normalization
│   └── matcher.py         # Candidate-job matching
├── data/
│   └── taxonomy.json      # Canonical skills and hierarchy
├── frontend/
│   └── index.html         # Upload form and results dashboard
├── requirements.txt
└── talentiq.db            # Created automatically
```

## Setup

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```powershell
.venv\Scripts\activate
```

An existing Hugging Face API key can be supplied through the dashboard or as an environment variable:

```bash
export HF_API_KEY="hf_your_api_key"
```

## Run

```bash
python run.py
```

Open <http://127.0.0.1:8000>.

## Usage

1. Upload one or more resumes.
2. Paste the complete job description.
3. Enter a Hugging Face API key if it is not configured as `HF_API_KEY`.
4. Select **Analyze Resumes**.
5. Review ranked candidates, match scores, skill coverage, gaps, and recommendations.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Check service status |
| `GET` | `/api/v1/skills/taxonomy` | Retrieve the skill taxonomy |
| `POST` | `/api/v1/parse` | Analyze one resume |
| `POST` | `/api/v1/parse/batch` | Analyze up to 20 resumes |
| `GET` | `/api/v1/jobs/{job_id}/candidates` | Retrieve saved candidates for a job |
