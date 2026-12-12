"""Tests for General-Purpose Natural Language Terminal Command Understanding."""

import io
import json
import subprocess
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
from rich.console import Console

from api.main import create_app
from core.interactive_terminal import InteractiveTerminal
from core.project_detector import ProjectDetector
from core.project_analyzer import ProjectAnalyzer
from core.project_command_engine import (
    ProjectCommandEngine,
    ProjectTask,
    CommandRiskLevel,
)


@pytest.fixture(scope="module")
def detector() -> ProjectDetector:
    return ProjectDetector()


@pytest.fixture(scope="module")
def analyzer(detector: ProjectDetector) -> ProjectAnalyzer:
    return ProjectAnalyzer(detector=detector)


@pytest.fixture(scope="module")
def win_engine() -> ProjectCommandEngine:
    return ProjectCommandEngine(target_os="Windows", target_shell="powershell")


@pytest.fixture(scope="module")
def linux_engine() -> ProjectCommandEngine:
    return ProjectCommandEngine(target_os="Linux", target_shell="bash")


@pytest.mark.parametrize("user_request,expected_cmd", [
    ("Check my Python version", "python --version"),
    ("Check which Python version I am using", "python --version"),
    ("Check my Node.js version", "node --version"),
    ("List all files in this folder", "Get-ChildItem"),
    ("Find all Python files", "Get-ChildItem -Recurse -Filter *.py"),
    ("Show my current directory", "Get-Location"),
    ("Check my Git version", "git --version"),
    ("Show my current Git branch", "git branch --show-current"),
    ("Check which process uses port 8765", "Get-NetTCPConnection -LocalPort 8765"),
    ("Show available disk space", "Get-PSDrive -PSProvider FileSystem"),
])
def test_windows_powershell_general_commands(tmp_path, detector, analyzer, win_engine, user_request, expected_cmd):
    det = detector.detect(tmp_path)
    ana = analyzer.analyze(tmp_path)

    with patch.object(subprocess, "run", side_effect=AssertionError("Must never execute")), \
         patch.object(subprocess, "Popen", side_effect=AssertionError("Must never execute")):
        rec = win_engine.recommend(user_request, det, ana, tmp_path)

    assert rec.detected_task == ProjectTask.GENERAL_TERMINAL_COMMAND
    assert rec.execution_allowed is False
    assert rec.risk_level == CommandRiskLevel.LOW
    assert len(rec.recommended_commands) >= 1
    assert rec.recommended_commands[0].command == expected_cmd
    assert len(rec.recommended_commands[0].explanation) > 0


@pytest.mark.parametrize("user_request,expected_cmd", [
    ("List all files in this folder", "ls -la"),
    ("Find all Python files", "find . -name '*.py'"),
    ("Show my current directory", "pwd"),
    ("Check which process uses port 8765", "lsof -i :8765"),
    ("Show available disk space", "df -h"),
])
def test_linux_bash_general_commands(tmp_path, detector, analyzer, linux_engine, user_request, expected_cmd):
    det = detector.detect(tmp_path)
    ana = analyzer.analyze(tmp_path)

    rec = linux_engine.recommend(user_request, det, ana, tmp_path)
    assert rec.detected_task == ProjectTask.GENERAL_TERMINAL_COMMAND
    assert rec.execution_allowed is False
    assert rec.recommended_commands[0].command == expected_cmd


@pytest.mark.parametrize("ambiguous_request", [
    "Check version",
    "Check which process uses port",
])
def test_ambiguous_general_commands_request_clarification(tmp_path, detector, analyzer, win_engine, ambiguous_request):
    det = detector.detect(tmp_path)
    ana = analyzer.analyze(tmp_path)

    rec = win_engine.recommend(ambiguous_request, det, ana, tmp_path)
    assert rec.detected_task == ProjectTask.GENERAL_TERMINAL_COMMAND
    assert rec.requires_clarification is True
    assert rec.clarification_question is not None
    assert rec.recommended_commands == []
    assert rec.execution_allowed is False


def test_project_specific_tasks_preserved_alongside_general_commands(tmp_path, detector, analyzer, win_engine):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()

    det = detector.detect(tmp_path)
    ana = analyzer.analyze(tmp_path)

    rec_run = win_engine.recommend("How do I run this project?", det, ana, tmp_path)
    assert rec_run.detected_task == ProjectTask.RUN_PROJECT
    assert rec_run.recommended_commands[0].command == "python app.py"

    rec_test = win_engine.recommend("Run tests", det, ana, tmp_path)
    assert rec_test.detected_task == ProjectTask.RUN_TESTS
    assert rec_test.recommended_commands[0].command == "python -m pytest"


def test_interactive_terminal_and_api_support_general_commands(tmp_path):
    (tmp_path / "requirements.txt").write_text("flask\n", encoding="utf-8")
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    term = InteractiveTerminal(
        initial_project_root=tmp_path,
        console=console,
        history_file_path=tmp_path / "hist.json",
        input_fn=lambda _: "s",
    )
    res = term.handle_input("Check which Python version I am using")
    assert res["action"] == "MANUAL_SHOW"
    assert res["command"] == "python --version"

    app = create_app(
        history_file_path=tmp_path / "api_hist.json",
        session_token="gen-tok",
        require_session_token=True,
    )
    client = TestClient(app)
    resp = client.post(
        "/api/v1/recommendations",
        json={"user_request": "Show my current Git branch", "project_path": str(tmp_path)},
        headers={"X-Session-Token": "gen-tok"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_task"] == "GENERAL_TERMINAL_COMMAND"
    assert data["execution_allowed"] is False
    assert data["recommended_commands"][0]["command"] == "git branch --show-current"


@pytest.mark.parametrize("user_request,expected_folder", [
    ("Create a folder named demo", "demo"),
    ("Create a directory called test", "test"),
    ("Make a new folder named projects", "projects"),
    ("Create folder demo", "demo"),
    ("Make directory demo", "demo"),
])
def test_create_directory_windows_powershell(tmp_path, detector, analyzer, win_engine, user_request, expected_folder):
    det = detector.detect(tmp_path)
    ana = analyzer.analyze(tmp_path)

    with patch.object(subprocess, "run", side_effect=AssertionError("Must never execute")), \
         patch.object(subprocess, "Popen", side_effect=AssertionError("Must never execute")):
        rec = win_engine.recommend(user_request, det, ana, tmp_path)

    assert rec.detected_task == ProjectTask.CREATE_DIRECTORY
    assert rec.execution_allowed is False
    assert rec.risk_level == CommandRiskLevel.MEDIUM
    assert len(rec.recommended_commands) == 1
    assert rec.recommended_commands[0].command == f'New-Item -ItemType Directory -Name "{expected_folder}"'
    assert not (tmp_path / expected_folder).exists()


def test_create_directory_linux_and_missing_or_unsafe_name(tmp_path, detector, analyzer, win_engine, linux_engine):
    det = detector.detect(tmp_path)
    ana = analyzer.analyze(tmp_path)

    rec_linux = linux_engine.recommend("Create a folder named demo", det, ana, tmp_path)
    assert rec_linux.detected_task == ProjectTask.CREATE_DIRECTORY
    assert rec_linux.recommended_commands[0].command == 'mkdir "demo"'

    rec_missing = win_engine.recommend("Create a new folder", det, ana, tmp_path)
    assert rec_missing.detected_task == ProjectTask.CREATE_DIRECTORY
    assert rec_missing.requires_clarification is True
    assert rec_missing.recommended_commands == []

    rec_unsafe = win_engine.recommend("Create a folder named ../escape", det, ana, tmp_path)
    assert rec_unsafe.detected_task == ProjectTask.CREATE_DIRECTORY
    assert rec_unsafe.recommended_commands == []


def test_create_directory_through_api_and_preview_architecture(tmp_path):
    app = create_app(
        history_file_path=tmp_path / "dir_api_hist.json",
        session_token="dir-tok",
        require_session_token=True,
    )
    client = TestClient(app)
    headers = {"X-Session-Token": "dir-tok"}

    r_rec = client.post(
        "/api/v1/recommendations",
        json={"user_request": "Create a folder named demo", "project_path": str(tmp_path)},
        headers=headers,
    )
    assert r_rec.status_code == 200
    rec_data = r_rec.json()
    assert rec_data["detected_task"] == "CREATE_DIRECTORY"
    assert rec_data["execution_allowed"] is False
    assert rec_data["recommended_commands"][0]["command"] == 'New-Item -ItemType Directory -Name "demo"'

    r_prev = client.post(
        "/api/v1/execution/preview",
        json={"user_request": "Create a folder named demo", "project_path": str(tmp_path)},
        headers=headers,
    )
    assert r_prev.status_code == 200
    prev_data = r_prev.json()
    assert prev_data["approval_required"] is True
    assert prev_data["http_approval_supported"] is False
    assert not (tmp_path / "demo").exists()

