"""Tests for Phase 17: FastAPI Debugging Endpoints."""

import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from api.main import create_app


@pytest.fixture
def dbg_client(tmp_path: Path):
    app = create_app(
        history_file_path=tmp_path / "api_dbg_hist.json",
        session_token="dbg-token-123",
        require_session_token=True,
    )
    client = TestClient(app)
    headers = {"X-Session-Token": "dbg-token-123"}
    return client, headers


def test_debugging_api_requires_auth(dbg_client):
    client, _ = dbg_client
    resp = client.post("/api/v1/debugging/analyze", json={"error_text": "SyntaxError: bad"})
    assert resp.status_code == 401


def test_debugging_api_analyze_get_and_history(dbg_client, tmp_path):
    client, headers = dbg_client
    proj = tmp_path / "py_dbg"
    proj.mkdir()
    (proj / "requirements.txt").write_text("fastapi\n", encoding="utf-8")

    r_ana = client.post(
        "/api/v1/debugging/analyze",
        json={
            "error_text": "ModuleNotFoundError: No module named 'fastapi'",
            "project_path": str(proj),
        },
        headers=headers,
    )
    assert r_ana.status_code == 200
    data = r_ana.json()
    assert data["is_analysis_only"] is True
    assert data["classification"]["ecosystem"] == "Python"
    did = data["diagnostic_id"]

    r_get = client.get(f"/api/v1/debugging/{did}", headers=headers)
    assert r_get.status_code == 200
    assert r_get.json()["diagnostic_id"] == did

    r_hist = client.get("/api/v1/debugging/history", headers=headers)
    assert r_hist.status_code == 200
    assert r_hist.json()["count"] == 1


def test_debugging_api_rejects_extra_fields_and_traversal(dbg_client, tmp_path):
    client, headers = dbg_client
    r_extra = client.post(
        "/api/v1/debugging/analyze",
        json={"error_text": "SyntaxError: bad", "auto_fix": True},
        headers=headers,
    )
    assert r_extra.status_code == 422

    r_trav = client.post(
        "/api/v1/debugging/analyze",
        json={"error_text": "SyntaxError: bad", "project_path": os.path.join(str(tmp_path), "..", "out")},
        headers=headers,
    )
    assert r_trav.status_code == 400
