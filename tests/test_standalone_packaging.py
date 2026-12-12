"""Tests for standalone backend packaging configuration and frozen-mode support."""

import hashlib
import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

import config
from api.main import create_app

_BUILD_SCRIPT = Path(__file__).resolve().parent.parent / "packaging" / "build_backend.py"
_SPEC = importlib.util.spec_from_file_location("local_build_backend", _BUILD_SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
artifact_filename = _MOD.artifact_filename
detect_target_id = _MOD.detect_target_id
sha256_file = _MOD.sha256_file


def test_packaging_files_exist():
    root = Path(__file__).resolve().parent.parent
    assert (root / "packaging" / "ai_terminal_backend.spec").is_file()
    assert (root / "packaging" / "build_backend.py").is_file()
    assert (root / "packaging" / "BUILD.md").is_file()


def test_target_id_and_artifact_naming():
    target_id = detect_target_id()
    assert "-" in target_id
    name = artifact_filename("win32-x64")
    assert name == "ai-terminal-backend-win32-x64.exe"
    assert artifact_filename("linux-x64") == "ai-terminal-backend-linux-x64"
    assert artifact_filename("darwin-arm64") == "ai-terminal-backend-darwin-arm64"


def test_sha256_file_computation(tmp_path: Path):
    sample = tmp_path / "sample.bin"
    payload = b"ai-terminal-assistant-test-payload"
    sample.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_file(sample) == expected


def test_api_accepts_managed_session_token(tmp_path: Path):
    token = "managed-extension-token-123456"
    app = create_app(
        history_file_path=tmp_path / "history.json",
        session_token=token,
    )
    client = TestClient(app)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    unauth = client.get("/api/v1/projects/current")
    assert unauth.status_code == 401

    auth = client.get("/api/v1/projects/current", headers={"X-Session-Token": token})
    assert auth.status_code == 200
    assert config.INTENTS_DATASET_PATH.is_file()
