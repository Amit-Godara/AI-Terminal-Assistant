"""Comprehensive Natural-Language Command Suggestion Benchmark & API Flow Tests.

Tests all 14 command categories with varied ordinary English phrasings,
multi-OS/shell generation (PowerShell, CMD, Bash, Zsh), ambiguous/unsupported
handling, and Phase 15 API data flow without executing any commands.
"""

import json
import subprocess
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from api.main import create_app
from core.project_command_engine import ProjectTask, CommandRiskLevel


@pytest.fixture(scope="module")
def api_client_factory(tmp_path_factory):
    root = tmp_path_factory.mktemp("nl_bench_proj")
    (root / "requirements.txt").write_text("fastapi\npytest\n", encoding="utf-8")
    (root / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (root / "tests").mkdir()

    app = create_app(
        history_file_path=root / "bench_hist.json",
        session_token="bench-tok",
        require_session_token=True,
        initial_project_root=root,
    )
    client = TestClient(app)
    headers = {"X-Session-Token": "bench-tok"}
    return client, headers, root


# ------------------------------------------------------------------------------
# 1. All 14 Command Categories (3+ Varied English Phrasings Each)
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("user_request,expected_task,expected_cmd,expected_risk", [
    # Navigation
    ("Where am I currently?", "GENERAL_TERMINAL_COMMAND", "Get-Location", "LOW"),
    ("Show my current directory", "GENERAL_TERMINAL_COMMAND", "Get-Location", "LOW"),
    ("Print the present working directory", "GENERAL_TERMINAL_COMMAND", "Get-Location", "LOW"),
    ("Show all files in this directory.", "GENERAL_TERMINAL_COMMAND", "Get-ChildItem", "LOW"),
    ("List all files in this folder", "GENERAL_TERMINAL_COMMAND", "Get-ChildItem", "LOW"),
    ("Move into the backend folder.", "GENERAL_TERMINAL_COMMAND", "Set-Location backend", "LOW"),
    ("Go one directory up.", "GENERAL_TERMINAL_COMMAND", "Set-Location ..", "LOW"),
    # Files and folders
    ("Create a folder named demo.", "CREATE_DIRECTORY", 'New-Item -ItemType Directory -Name "demo"', "MEDIUM"),
    ("Create a directory called test", "CREATE_DIRECTORY", 'New-Item -ItemType Directory -Name "test"', "MEDIUM"),
    ("Make a new folder named projects", "CREATE_DIRECTORY", 'New-Item -ItemType Directory -Name "projects"', "MEDIUM"),
    ("Make an empty file called test.py.", "GENERAL_TERMINAL_COMMAND", 'New-Item -ItemType File -Name "test.py"', "MEDIUM"),
    ("Copy app.py into the backup folder.", "GENERAL_TERMINAL_COMMAND", 'Copy-Item "app.py" -Destination "backup"', "MEDIUM"),
    ("Rename old.txt to new.txt.", "GENERAL_TERMINAL_COMMAND", 'Rename-Item "old.txt" "new.txt"', "MEDIUM"),
    ("Delete temp.log", "GENERAL_TERMINAL_COMMAND", 'Remove-Item "temp.log"', "HIGH"),
    # Viewing files
    ("Show the contents of README.md", "GENERAL_TERMINAL_COMMAND", 'Get-Content "README.md"', "LOW"),
    ("Read config.py", "GENERAL_TERMINAL_COMMAND", 'Get-Content "config.py"', "LOW"),
    ("Show the first 20 lines of app.py", "GENERAL_TERMINAL_COMMAND", 'Get-Content "app.py" -Head 20', "LOW"),
    # Searching
    ("Find all Python files in this project.", "GENERAL_TERMINAL_COMMAND", "Get-ChildItem -Recurse -Filter *.py", "LOW"),
    ("Search for the word authentication in my files.", "GENERAL_TERMINAL_COMMAND", 'Select-String -Path * -Pattern "authentication" -Recurse', "LOW"),
    ("Find where Python is installed.", "GENERAL_TERMINAL_COMMAND", "Get-Command python", "LOW"),
    # Permissions
    ("Check permissions on deploy.sh", "GENERAL_TERMINAL_COMMAND", 'Get-Acl "deploy.sh"', "LOW"),
    ("Make script.sh executable", "GENERAL_TERMINAL_COMMAND", 'icacls "script.sh" /grant Everyone:RX', "HIGH"),
    # System & Processes
    ("Show running processes", "GENERAL_TERMINAL_COMMAND", "Get-Process", "LOW"),
    ("Show available disk space", "GENERAL_TERMINAL_COMMAND", "Get-PSDrive -PSProvider FileSystem", "LOW"),
    ("Show system information", "GENERAL_TERMINAL_COMMAND", "Get-ComputerInfo", "LOW"),
    ("Show environment variables", "GENERAL_TERMINAL_COMMAND", "Get-ChildItem Env:", "LOW"),
    # Networking
    ("Check whether google.com is reachable.", "GENERAL_TERMINAL_COMMAND", "Test-Connection google.com -Count 4", "LOW"),
    ("Show which processes are listening on port 8765.", "GENERAL_TERMINAL_COMMAND", "Get-NetTCPConnection -LocalPort 8765", "LOW"),
    ("Find the IP address of this machine.", "GENERAL_TERMINAL_COMMAND", "Get-NetIPAddress", "LOW"),
    # Archives
    ("Compress the logs folder into logs.zip", "GENERAL_TERMINAL_COMMAND", 'Compress-Archive -Path "logs" -DestinationPath "logs.zip"', "MEDIUM"),
    ("Extract archive.zip", "GENERAL_TERMINAL_COMMAND", 'Expand-Archive -Path "archive.zip" -DestinationPath "."', "MEDIUM"),
    # Text processing & shell utilities
    ("Count lines in app.py", "GENERAL_TERMINAL_COMMAND", '(Get-Content "app.py" | Measure-Object -Line).Lines', "LOW"),
    ("Sort lines in names.txt", "GENERAL_TERMINAL_COMMAND", 'Get-Content "names.txt" | Sort-Object', "LOW"),
    ("Clear the terminal", "GENERAL_TERMINAL_COMMAND", "Clear-Host", "LOW"),
    ("Show command history", "GENERAL_TERMINAL_COMMAND", "Get-History", "LOW"),
    # Git
    ("Check whether I have uncommitted changes.", "GENERAL_TERMINAL_COMMAND", "git status", "LOW"),
    ("Show my recent commits.", "GENERAL_TERMINAL_COMMAND", "git log -n 10 --oneline", "LOW"),
    ("Create a new branch called feature-login.", "GENERAL_TERMINAL_COMMAND", "git checkout -b feature-login", "MEDIUM"),
    ("Show my current Git branch", "GENERAL_TERMINAL_COMMAND", "git branch --show-current", "LOW"),
    # Python & Package Managers
    ("Tell me which Python version is installed.", "GENERAL_TERMINAL_COMMAND", "python --version", "LOW"),
    ("Create a virtual environment.", "GENERAL_TERMINAL_COMMAND", "python -m venv .venv", "MEDIUM"),
    ("Show all installed Python packages.", "GENERAL_TERMINAL_COMMAND", "python -m pip list", "LOW"),
    ("Install fastapi", "INSTALL_DEPENDENCIES", "python -m pip install fastapi", "MEDIUM"),
    # Project tasks
    ("How do I run this project?", "RUN_PROJECT", "python app.py", "MEDIUM"),
    ("Run the test suite", "RUN_TESTS", "python -m pytest", "MEDIUM"),
])
def test_nl_command_suggestions_via_api(api_client_factory, user_request, expected_task, expected_cmd, expected_risk):
    client, headers, _ = api_client_factory
    with patch.object(subprocess, "Popen", side_effect=AssertionError("Never execute during recommendation")):
        resp = client.post(
            "/api/v1/recommendations",
            json={"user_request": user_request, "target_os": "Windows", "target_shell": "powershell"},
            headers=headers,
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_task"] == expected_task
    assert data["execution_allowed"] is False
    assert data["risk_level"] == expected_risk
    assert data["target_os"] == "Windows"
    assert data["target_shell"] == "powershell"
    assert len(data["recommended_commands"]) >= 1
    assert data["recommended_commands"][0]["command"] == expected_cmd
    assert len(data["recommended_commands"][0]["explanation"]) > 0


# ------------------------------------------------------------------------------
# 2. Multi-OS & Shell Generation (PowerShell, CMD, Bash, Zsh)
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("target_os,target_shell,expected_hidden,expected_cwd", [
    ("Windows", "powershell", "Get-ChildItem -Force", "Get-Location"),
    ("Windows", "cmd", "dir /a", "cd"),
    ("Linux", "bash", "ls -la", "pwd"),
    ("macOS", "zsh", "ls -la", "pwd"),
])
def test_cross_platform_os_and_shell_generation(api_client_factory, target_os, target_shell, expected_hidden, expected_cwd):
    client, headers, _ = api_client_factory

    r1 = client.post(
        "/api/v1/recommendations",
        json={"user_request": "Show all files including hidden files.", "target_os": target_os, "target_shell": target_shell},
        headers=headers,
    )
    assert r1.status_code == 200
    assert r1.json()["recommended_commands"][0]["command"] == expected_hidden

    r2 = client.post(
        "/api/v1/recommendations",
        json={"user_request": "Show my current directory.", "target_os": target_os, "target_shell": target_shell},
        headers=headers,
    )
    assert r2.status_code == 200
    assert r2.json()["recommended_commands"][0]["command"] == expected_cwd


# ------------------------------------------------------------------------------
# 3. Ambiguous & Unsupported Request Handling
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("ambiguous_query", [
    "Delete it",
    "Install the package",
    "Check the version",
    "Move this",
])
def test_ambiguous_requests_ask_clarification(api_client_factory, ambiguous_query):
    client, headers, _ = api_client_factory
    resp = client.post(
        "/api/v1/recommendations",
        json={"user_request": ambiguous_query},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["requires_clarification"] is True
    assert data["clarification_question"]
    assert data["recommended_commands"] == []
    assert data["execution_allowed"] is False


@pytest.mark.parametrize("unsupported_query", [
    "Book me a flight to Paris",
    "Play some jazz music",
    "Order a pepperoni pizza",
])
def test_unsupported_requests_return_unknown_without_hallucinating(api_client_factory, unsupported_query):
    client, headers, _ = api_client_factory
    resp = client.post(
        "/api/v1/recommendations",
        json={"user_request": unsupported_query},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_task"] == "UNKNOWN_PROJECT_TASK"
    assert data["recommended_commands"] == []
    assert data["execution_allowed"] is False
