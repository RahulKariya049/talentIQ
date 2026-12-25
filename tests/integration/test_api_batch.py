"""Integration test for the full M6 API flow with a 30-resume batch."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.app import create_app

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def test_full_30_resume_batch_flow(tmp_path: Path) -> None:
    """JD analyze/edit -> 30-resume upload -> results -> detail -> rescore -> override -> CSV."""
    app = create_app(
        db_path=tmp_path / "test_v2.db",
        upload_dir=tmp_path / "uploads",
    )
    client = TestClient(app)

    # 1. Health & taxonomy search
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["version"] == "2.0"

    tax = client.get("/api/v1/skills/taxonomy?q=python")
    assert tax.status_code == 200
    assert any(s["id"] == "python" for s in tax.json()["skills"])

    # 2. Analyze JD and edit a requirement
    jd_text = (
        "Senior Backend Engineer\n"
        "Required:\n- Python, FastAPI, PostgreSQL\n"
        "Preferred:\n- Docker\n"
    )
    jd_resp = client.post("/api/v1/jd/analyze", json={"text": jd_text})
    assert jd_resp.status_code == 200
    reqs = jd_resp.json()["requirements"]
    for req in reqs:
        if req["canonical_id"] == "fastapi":
            req["importance"] = "must_have"

    # 3. Upload 30 resumes (14 normal, 14 dark_bg, 2 hidden_instruction)
    normal_bytes = (FIXTURES_DIR / "normal_resume.pdf").read_bytes()
    dark_bytes = (FIXTURES_DIR / "dark_bg_resume.pdf").read_bytes()
    blocked_bytes = (FIXTURES_DIR / "hidden_instruction_resume.pdf").read_bytes()

    files = []
    for i in range(14):
        files.append(("files", (f"normal_{i}.pdf", normal_bytes, "application/pdf")))
        files.append(("files", (f"dark_{i}.pdf", dark_bytes, "application/pdf")))
    for i in range(2):
        files.append(("files", (f"blocked_{i}.pdf", blocked_bytes, "application/pdf")))
    assert len(files) == 30

    batch_resp = client.post(
        "/api/v1/batches",
        data={
            "jd_text": jd_text,
            "requirements": json.dumps(reqs),
            "llm_mode": "off",
        },
        files=files,
    )
    assert batch_resp.status_code == 200
    batch_id = batch_resp.json()["batch_id"]
    assert batch_resp.json()["total_files"] == 30

    # 4. Poll until completed
    status_data = {}
    for _ in range(100):
        st = client.get(f"/api/v1/batches/{batch_id}")
        assert st.status_code == 200
        status_data = st.json()
        if status_data["status"] == "completed":
            break
        time.sleep(0.05)
    assert status_data["status"] == "completed"
    assert status_data["completed_files"] == 30

    # 5. Results: 28 ranked (degraded under LLM_MODE=off) + 2 blocked
    res_resp = client.get(f"/api/v1/batches/{batch_id}/results")
    assert res_resp.status_code == 200
    results = res_resp.json()
    assert len(results["ranked"]) == 28
    assert len(results["blocked"]) == 2
    assert all(c["status"] == "degraded" for c in results["ranked"])

    # 6. Candidate detail: breakdown sums to final_score
    top_cid = results["ranked"][0]["candidate_id"]
    det = client.get(f"/api/v1/batches/{batch_id}/candidates/{top_cid}")
    assert det.status_code == 200
    det_json = det.json()
    assert det_json["source_text"]
    sc = det_json["score"]
    assert round(sum(it["points"] for it in sc["items"]), 2) == sc["final_score"]

    # 7. Instant rescore (L7 only)
    rescore = client.post(
        f"/api/v1/batches/{batch_id}/rescore",
        json={
            "weights": {"skill_fit": 0.8, "experience": 0.1, "oss": 0.1},
            "thresholds": {"strong": 85, "possible": 60},
        },
    )
    assert rescore.status_code == 200
    assert len(rescore.json()["ranked"]) == 28

    # 8. Override / unblock one blocked candidate
    blocked_cid = results["blocked"][0]["candidate_id"]
    ov = client.post(
        f"/api/v1/batches/{batch_id}/candidates/{blocked_cid}/override",
        json={"action": "unblock"},
    )
    assert ov.status_code == 200
    assert ov.json()["overridden"] is True
    assert ov.json()["score"] is not None

    after_ov = client.get(f"/api/v1/batches/{batch_id}/results").json()
    assert len(after_ov["ranked"]) == 29
    assert len(after_ov["blocked"]) == 1

    # 9. CSV export
    csv_resp = client.get(f"/api/v1/batches/{batch_id}/export.csv")
    assert csv_resp.status_code == 200
    rows = list(csv.reader(io.StringIO(csv_resp.text)))
    assert rows[0][0] == "rank"
    assert len(rows) == 30  # header + 29 ranked

    # 10. Consistent error shape
    missing = client.get("/api/v1/batches/nonexistent-id")
    assert missing.status_code == 404
    err = missing.json()
    assert err["error"]["code"] == "BATCH_NOT_FOUND"
