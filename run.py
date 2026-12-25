"""Local entry point for TalentIQ v2 API + Dashboard (127.0.0.1:8000)."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "backend.api.app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_includes=["*.py"],
        reload_excludes=["uploads/*", "cache/*", "*.db", ".venv/*"],
    )
