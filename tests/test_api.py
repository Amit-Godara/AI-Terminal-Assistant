"""Tests for Phase 15: Shared Local API & Service Architecture."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from api.main import create_app
from api.security import validate_bind_host, MAX_REQUEST_BODY_BYTES


@pytest.fixture
def api_client(tmp_path: Path):
    hist_path = tmp_path / "api_history.json"
    app = create_app(
        history_file_path=hist_path,
        session_token="test-local-token-12345",
        require_session_token=True,
    )
    client = TestClient(app)
    headers = {"X-Session-Token": "test-local-token-12345"}
    return client, headers, app


# ------------------------------------------------------------------------------
# 1. Health & OpenAPI Documentation
# ------------------------------------------------------------------------------

def test_health_endpoint(api_client):
    client, _, _ = api_client
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["bind_scope"] == "127.0.0.1"
    assert data["execution_via_http_allowed"] is False


def test_openapi_schema_exposed_locally(api_client):
    client, _, _ = api_client
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    assert "/api/v1/projects/detect" in resp.json()["paths"]


# ------------------------------------------------------------------------------
# 2. Session Token, Host Header, Size Limit & Binding Security
# ------------------------------------------------------------------------------

def test_session_token_required_for_protected_endpoints(api_client, tmp_path):
    client, headers, _ = api_client
    r_no_token = client.get("/api/v1/projects/current")
    assert r_no_token.status_code == 401

    r_bad_token = client.get("/api/v1/projects/current", headers={"X-Session-Token": "wrong"})
    assert r_bad_token.status_code == 401

    r_ok = client.get("/api/v1/projects/current", headers=headers)
    assert r_ok.status_code == 200


def test_non_localhost_host_header_rejected(api_client):
    client, headers, _ = api_client
    resp = client.get("/api/v1/health", headers={**headers, "Host": "evil.example.com"})
    assert resp.status_code == 403


def test_request_size_limit_enforced(api_client):
    client, headers, _ = api_client
    oversized = {"user_request": "A" * (MAX_REQUEST_BODY_BYTES + 100)}
    resp = client.post("/api/v1/recommendations", json=oversized, headers=headers)
    assert resp.status_code == 413


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "192.168.1.10", "10.0.0.5", "example.com"])
def test_non_localhost_binding_rejected(bad_host):
    with pytest.raises(ValueError):
        validate_bind_host(bad_host)


@pytest.mark.parametrize("good_host", ["127.0.0.1", "localhost", "::1"])
def test_localhost_binding_allowed(good_host):
    assert validate_bind_host(good_host) == good_host


# ------------------------------------------------------------------------------
# 3. Project Detection, Analysis & Switching
# ------------------------------------------------------------------------------

def test_project_detect_and_analyze(api_client, tmp_path):
    client, headers, _ = api_client
    proj = tmp_path / "py_app"
    proj.mkdir()
    (proj / "requirements.txt").write_text("fastapi\npytest\n", encoding="utf-8")
    (proj / "main.py").write_text("print('hi')\n", encoding="utf-8")

    r_det = client.post("/api/v1/projects/detect", json={"project_path": str(proj)}, headers=headers)
    assert r_det.status_code == 200
    assert "Python" in r_det.json()["detected_languages"]

    r_ana = client.post("/api/v1/projects/analyze", json={"project_path": str(proj)}, headers=headers)
    assert r_ana.status_code == 200
    assert "fastapi" in r_ana.json()["dependencies"]


def test_project_switch_and_current(api_client, tmp_path):
    client, headers, _ = api_client
    proj = tmp_path / "node_app"
    proj.mkdir()
    (proj / "package.json").write_text(json.dumps({"name": "node_app", "scripts": {"dev": "vite"}}), encoding="utf-8")

    r_sw = client.post("/api/v1/projects/switch", json={"project_path": str(proj)}, headers=headers)
    assert r_sw.status_code == 200
    assert r_sw.json()["switched"] is True

    r_cur = client.get("/api/v1/projects/current", headers=headers)
    assert r_cur.status_code == 200
    assert r_cur.json()["has_active_project"] is True
    assert r_cur.json()["project_name"] == "node_app"


# ------------------------------------------------------------------------------
# 4. Path Traversal, Protected Directories & External Symlinks
# ------------------------------------------------------------------------------

def test_path_traversal_and_protected_dir_rejected(api_client, tmp_path):
    client, headers, _ = api_client

    r_trav = client.post(
        "/api/v1/projects/detect",
        json={"project_path": os.path.join(str(tmp_path), "..", "outside")},
        headers=headers,
    )
    assert r_trav.status_code == 400

    sys_dir = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    if sys_dir.exists():
        r_sys = client.post(
            "/api/v1/projects/analyze",
            json={"project_path": str(sys_dir)},
            headers=headers,
        )
        assert r_sys.status_code == 400


def test_external_symlink_rejected(api_client, tmp_path):
    client, headers, _ = api_client
    outside = tmp_path.parent / f"api_ext_{tmp_path.name}"
    outside.mkdir(exist_ok=True)
    link_dir = tmp_path / "linked_proj"
    try:
        link_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on Windows")

    r = client.post("/api/v1/projects/detect", json={"project_path": str(link_dir)}, headers=headers)
    assert r.status_code == 400


# ------------------------------------------------------------------------------
# 5. Recommendations & Invalid Requests
# ------------------------------------------------------------------------------

def test_recommendations_endpoint(api_client, tmp_path):
    client, headers, _ = api_client
    proj = tmp_path / "rec_proj"
    proj.mkdir()
    (proj / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (proj / "tests").mkdir()

    resp = client.post(
        "/api/v1/recommendations",
        json={"user_request": "How do I run tests?", "project_path": str(proj)},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_task"] == "RUN_TESTS"
    assert data["execution_allowed"] is False
    assert data["execution_eligible"] is True
    assert data["recommended_commands"][0]["command"] == "python -m pytest"
    assert data["recommended_commands"][0]["arguments"] == ["-m", "pytest"]


def test_invalid_request_payload_rejected(api_client):
    client, headers, _ = api_client
    resp = client.post("/api/v1/recommendations", json={"user_request": ""}, headers=headers)
    assert resp.status_code == 422


# ------------------------------------------------------------------------------
# 6. Execution Previews, Expiration, Cancellation & Approval Bypass Prevention
# ------------------------------------------------------------------------------

def test_execution_preview_status_and_cancel_without_execution(api_client, tmp_path):
    client, headers, _ = api_client
    proj = tmp_path / "exec_proj"
    proj.mkdir()
    (proj / "requirements.txt").write_text("flask\n", encoding="utf-8")
    (proj / "app.py").write_text("print('never_executed')\n", encoding="utf-8")

    with patch.object(subprocess, "Popen", side_effect=AssertionError("API must never execute commands")):
        r_prev = client.post(
            "/api/v1/execution/preview",
            json={"user_request": "Run this project", "project_path": str(proj)},
            headers=headers,
        )
        assert r_prev.status_code == 200
        pdata = r_prev.json()
        assert pdata["http_approval_supported"] is False
        assert pdata["approval_required"] is True
        assert pdata["status"] == "PREVIEW_CREATED"

        pid = pdata["preview_id"]
        r_get = client.get(f"/api/v1/execution/{pid}", headers=headers)
        assert r_get.status_code == 200
        assert r_get.json()["preview_id"] == pid

        r_can = client.post(f"/api/v1/execution/{pid}/cancel", headers=headers)
        assert r_can.status_code == 200
        assert r_can.json()["status"] == "REJECTED"


def test_preview_expiration_and_project_switch_invalidation(api_client, tmp_path):
    client, headers, app = api_client
    proj1 = tmp_path / "p1"
    proj1.mkdir()
    (proj1 / "requirements.txt").write_text("flask\n", encoding="utf-8")
    (proj1 / "app.py").write_text("", encoding="utf-8")

    proj2 = tmp_path / "p2"
    proj2.mkdir()
    (proj2 / "package.json").write_text(json.dumps({"name": "p2"}), encoding="utf-8")

    client.post("/api/v1/projects/switch", json={"project_path": str(proj1)}, headers=headers)
    r_prev = client.post("/api/v1/execution/preview", json={"user_request": "Run project"}, headers=headers)
    pid = r_prev.json()["preview_id"]

    # Switching project invalidates pending previews
    client.post("/api/v1/projects/switch", json={"project_path": str(proj2)}, headers=headers)
    r_after_switch = client.get(f"/api/v1/execution/{pid}", headers=headers)
    assert r_after_switch.json()["status"] == "REJECTED"

    # Explicit expiration check
    r_prev2 = client.post(
        "/api/v1/execution/preview",
        json={"user_request": "Run project", "project_path": str(proj1)},
        headers=headers,
    )
    pid2 = r_prev2.json()["preview_id"]
    app.state.execution_service._previews[pid2].expires_at = (datetime.now() - timedelta(seconds=10)).isoformat()
    r_exp = client.get(f"/api/v1/execution/{pid2}", headers=headers)
    assert r_exp.json()["status"] == "REJECTED"


def test_approval_bypass_via_http_rejected(api_client, tmp_path):
    client, headers, _ = api_client
    proj = tmp_path / "bypass_proj"
    proj.mkdir()
    (proj / "requirements.txt").write_text("flask\n", encoding="utf-8")
    (proj / "app.py").write_text("", encoding="utf-8")

    # Extra `approved: true` field is forbidden by StrictRequestModel
    r_forbid = client.post(
        "/api/v1/execution/preview",
        json={"user_request": "Run project", "project_path": str(proj), "approved": True},
        headers=headers,
    )
    assert r_forbid.status_code == 422

    # No /approve or /execute HTTP route exists
    r_no_exec = client.post("/api/v1/execution/execute", json={}, headers=headers)
    assert r_no_exec.status_code in (404, 405)


# ------------------------------------------------------------------------------
# 7. History Sanitization & Secret Leakage Prevention
# ------------------------------------------------------------------------------

def test_history_sanitization_strips_secrets_and_tokens(api_client, tmp_path):
    client, headers, app = api_client
    app.state.history_service.history_manager.log_entry({
        "execution_id": "exec-999",
        "command": "python app.py",
        "execution_status": "COMPLETED",
        "approval_token": "hmac-secret-value-must-not-leak",
        "api_key": "sk-1234567890",
        "db_password": "secret-password",
    })

    r_list = client.get("/api/v1/history", headers=headers)
    assert r_list.status_code == 200
    body_str = json.dumps(r_list.json())
    assert "exec-999" in body_str
    assert "hmac-secret-value-must-not-leak" not in body_str
    assert "sk-1234567890" not in body_str
    assert "secret-password" not in body_str

    r_item = client.get("/api/v1/history/exec-999", headers=headers)
    assert r_item.status_code == 200
    assert "approval_token" not in r_item.json()


# ------------------------------------------------------------------------------
# 8. CLI Backward Compatibility
# ------------------------------------------------------------------------------

def test_cli_help_includes_api_and_copilot_flags():
    proc = subprocess.run(
        [sys.executable, "app.py", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    assert "--api" in proc.stdout
    assert "--port" in proc.stdout
    assert "--copilot" in proc.stdout
    assert "--query" in proc.stdout
