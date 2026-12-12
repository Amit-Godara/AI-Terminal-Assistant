"""Tests for Phase 17: DebuggingService & CLI Integration."""

import io
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
from rich.console import Console

from core.interactive_terminal import InteractiveTerminal
from services.project_service import ProjectService
from services.debugging_service import DebuggingService
from utils.history import HistoryManager


def test_debugging_service_analyze_and_history(tmp_path):
    (tmp_path / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    hist = HistoryManager(tmp_path / "hist.json")
    proj_svc = ProjectService()
    dbg_svc = DebuggingService(project_service=proj_svc, history_manager=hist)

    ok, report, err = dbg_svc.analyze(
        error_text="ModuleNotFoundError: No module named 'fastapi'",
        project_path=tmp_path,
    )
    assert ok is True
    assert err is None
    assert report is not None
    assert report.classification.ecosystem == "Python"
    assert dbg_svc.get_report(report.diagnostic_id) is not None

    history = dbg_svc.get_history()
    assert len(history) == 1
    assert history[0]["entry_type"] == "DEBUG_DIAGNOSIS"


def test_debugging_service_rejects_traversal_and_external_symlink(tmp_path):
    proj_svc = ProjectService()
    dbg_svc = DebuggingService(project_service=proj_svc, history_manager=HistoryManager(tmp_path / "h.json"))

    ok_trav, _, _ = dbg_svc.analyze("SyntaxError: invalid", project_path=os.path.join(str(tmp_path), "..", "out"))
    assert ok_trav is False

    outside = tmp_path.parent / f"dbg_ext_{tmp_path.name}"
    outside.mkdir(exist_ok=True)
    link_dir = tmp_path / "ext_link"
    try:
        link_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on Windows")

    ok_sym, _, _ = dbg_svc.analyze("SyntaxError: invalid", project_path=link_dir)
    assert ok_sym is False


def test_cli_debug_command_and_nl_debugging_no_execution(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)

    term = InteractiveTerminal(
        initial_project_root=tmp_path,
        console=console,
        history_file_path=tmp_path / "cli_hist.json",
        input_fn=lambda _: "",
    )

    with patch.object(subprocess, "Popen", side_effect=AssertionError("Debugging must not execute")):
        res1 = term.handle_input("/debug ModuleNotFoundError: No module named 'pytest'")
        assert res1["action"] == "DEBUG_DIAGNOSIS"
        assert "Error Diagnosis Report" in buf.getvalue()

        res2 = term.handle_input("Explain this error: npm ERR! Missing script: 'dev'")
        assert res2["action"] == "DEBUG_DIAGNOSIS"
        assert res2["report"].classification.error_type == "MissingPackageScript"
