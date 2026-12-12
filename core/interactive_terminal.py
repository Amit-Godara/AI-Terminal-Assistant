"""Interactive Terminal Approval & Project Execution Workflow (Phase 14).

Integrates Phase 10 (ProjectDetector), Phase 11 (ProjectAnalyzer),
Phase 12 (ProjectCommandEngine), and Phase 13.1 (ProjectExecutionEngine)
into a Rich-based interactive terminal copilot with a strict, fail-closed
human approval boundary.
"""

from datetime import datetime
import logging
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, TextIO, Union

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import config
from core.project_detector import (
    ProjectDetector,
    ProjectDetectionResult,
    DetectionStatus,
    IGNORED_DIRS,
)
from core.project_analyzer import (
    ProjectAnalyzer,
    ProjectAnalysisResult,
)
from core.project_command_engine import (
    ProjectCommandEngine,
    ProjectCommandRecommendation,
    RecommendedCommand,
    ProjectTask,
)
from core.project_execution_engine import (
    ProjectExecutionEngine,
    ExecutionPreview,
    ExecutionApproval,
    ProjectExecutionResult,
    ExecutionStatus,
    ExecutionRiskLevel,
)
from core.debugging_engine import (
    DebuggingEngine,
    DebuggingRequest,
    DebuggingReport,
)
from utils.history import HistoryManager

logger = logging.getLogger(__name__)

APP_VERSION = "2.0.0 (Phase 14 Copilot)"


class ProjectContextManager:
    """Manages the active authorized project directory, detection, and analysis."""

    def __init__(
        self,
        detector: Optional[ProjectDetector] = None,
        analyzer: Optional[ProjectAnalyzer] = None,
    ) -> None:
        self.detector = detector or ProjectDetector()
        self.analyzer = analyzer or ProjectAnalyzer(detector=self.detector)
        self.protected_dirs = [
            p.resolve() for p in getattr(config, "PROTECTED_SYSTEM_DIRS", [])
        ] + [
            p.resolve() for p in getattr(config, "PROTECTED_ROOT_DIRS", [])
        ]

        self.authorized_project_root: Optional[Path] = None
        self.detection_result: Optional[ProjectDetectionResult] = None
        self.analysis_result: Optional[ProjectAnalysisResult] = None
        self.last_error: Optional[str] = None

    def validate_directory(self, candidate: Union[str, Path]) -> tuple[bool, Optional[Path], Optional[str]]:
        """Validates a project directory path (no traversal, exists, not protected, symlink-safe)."""
        raw = str(candidate).strip()
        if not raw:
            return False, None, "Project path cannot be empty."

        p = Path(raw)
        if ".." in p.parts:
            return False, None, f"Security: Path traversal ('..') rejected in '{raw}'."

        try:
            # Check if path itself is a symlink pointing to a protected/external area
            resolved = p.resolve()
        except Exception as exc:
            return False, None, f"Failed to resolve project path '{raw}': {exc}"

        if not resolved.exists() or not resolved.is_dir():
            return False, None, f"Project directory does not exist: '{resolved}'."

        for prot in self.protected_dirs:
            if resolved == prot or (
                prot in getattr(config, "PROTECTED_SYSTEM_DIRS", []) and prot in resolved.parents
            ):
                return False, None, f"Security: Protected system/root directory '{resolved}' cannot be used as a project root."

        # If symlink, ensure symlink target is not a protected dir (already checked above)
        # and if it's a symlink inside a parent, warn/reject if pointing outside parent
        if p.is_symlink():
            try:
                parent_resolved = p.parent.resolve()
                if resolved != parent_resolved and parent_resolved not in resolved.parents:
                    return False, None, f"Security: Symlink '{raw}' points outside its parent directory ('{resolved}')."
            except Exception:
                return False, None, f"Security: Could not verify symlink target for '{raw}'."

        return True, resolved, None

    def select_project(self, project_path: Union[str, Path]) -> tuple[bool, Optional[str]]:
        """Validates, detects, and analyzes an explicitly selected project directory."""
        ok, resolved, err = self.validate_directory(project_path)
        if not ok or resolved is None:
            self.last_error = err
            return False, err

        det = self.detector.detect(resolved)
        if not det.is_valid_directory:
            self.last_error = f"Invalid project directory: {resolved}"
            return False, self.last_error

        ana = self.analyzer.analyze(resolved)
        self.authorized_project_root = resolved
        self.detection_result = det
        self.analysis_result = ana
        self.last_error = None
        return True, None

    def clear_project(self) -> None:
        self.authorized_project_root = None
        self.detection_result = None
        self.analysis_result = None

    def discover_nearby_projects(
        self,
        search_root: Union[str, Path],
        max_projects: int = 15,
    ) -> List[Dict[str, Any]]:
        """Discovers software projects in immediate subdirectories of search_root (bounded depth=1)."""
        ok, resolved_base, _ = self.validate_directory(search_root)
        if not ok or resolved_base is None:
            return []

        discovered: List[Dict[str, Any]] = []

        # Check search_root itself first
        det_self = self.detector.detect(resolved_base)
        if det_self.detection_status == DetectionStatus.SUCCESS:
            discovered.append({
                "path": str(resolved_base),
                "name": resolved_base.name,
                "languages": det_self.detected_languages,
                "frameworks": det_self.frameworks,
            })

        try:
            for entry in sorted(os.scandir(resolved_base), key=lambda e: e.name.lower()):
                if len(discovered) >= max_projects:
                    break
                if not entry.is_dir(follow_symlinks=False):
                    continue
                if entry.name in IGNORED_DIRS or entry.name.startswith("."):
                    continue
                sub_path = Path(entry.path)
                sub_ok, sub_resolved, _ = self.validate_directory(sub_path)
                if not sub_ok or sub_resolved is None:
                    continue
                det = self.detector.detect(sub_resolved)
                if det.detection_status == DetectionStatus.SUCCESS:
                    discovered.append({
                        "path": str(sub_resolved),
                        "name": sub_resolved.name,
                        "languages": det.detected_languages,
                        "frameworks": det.frameworks,
                    })
        except OSError:
            pass

        return discovered


class TrustedTerminalApproval:
    """Genuine interactive terminal confirmation boundary.

    Fail-closed:
    - Refuses approval if stdin is not interactive (unless explicit test TTY mock).
    - Defaults to rejection on Enter, invalid input, EOF, or Ctrl+C.
    - Never reads approval from AI messages, READMEs, or environment variables.
    """

    def __init__(
        self,
        console: Console,
        input_fn: Optional[Callable[[str], str]] = None,
        stdin_stream: Optional[TextIO] = None,
    ) -> None:
        self.console = console
        self.input_fn = input_fn or input
        self.stdin_stream = stdin_stream

    def is_interactive(self) -> bool:
        stream = self.stdin_stream if self.stdin_stream is not None else sys.stdin
        if stream is None:
            return False
        isatty_fn = getattr(stream, "isatty", None)
        if callable(isatty_fn):
            try:
                return bool(isatty_fn())
            except Exception:
                return False
        return False

    def display_preview(self, preview: ExecutionPreview) -> None:
        """Displays the exact execution preview before requesting human approval."""
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold yellow", justify="right")
        table.add_column(style="white")

        table.add_row("Preview ID:", preview.preview_id)
        table.add_row("Project:", preview.project_name or Path(preview.authorized_project_root).name)
        table.add_row("Command:", f"[bold cyan]{preview.command}[/bold cyan]")
        table.add_row("Executable:", preview.executable)
        table.add_row("Arguments:", " ".join(preview.arguments) if preview.arguments else "(none)")
        table.add_row("Working Directory:", preview.working_directory)
        risk_color = "red" if preview.risk_level == ExecutionRiskLevel.HIGH else (
            "yellow" if preview.risk_level == ExecutionRiskLevel.MEDIUM else "green"
        )
        table.add_row("Risk Level:", f"[bold {risk_color}]{preview.risk_level.value}[/bold {risk_color}]")
        table.add_row("Project Code Execution:", "[bold yellow]YES[/bold yellow]" if preview.executes_project_code else "NO")
        table.add_row("Evidence:", f"{preview.evidence_source} ({preview.evidence_category.value})")
        table.add_row("Timeout:", f"{preview.timeout_seconds}s")

        if preview.warnings:
            table.add_row("Warnings:", "\n".join(f"• {w}" for w in preview.warnings))

        self.console.print(
            Panel(
                table,
                title="[bold yellow]EXECUTION PREVIEW[/bold yellow]",
                border_style="yellow",
                box=box.DOUBLE,
            )
        )

    def confirm(self, preview: ExecutionPreview) -> bool:
        """Trusted callback passed to ProjectExecutionEngine.authorize_preview()."""
        if preview.is_blocked or preview.risk_level == ExecutionRiskLevel.HIGH:
            self.console.print(
                f"[bold red]BLOCKED:[/bold red] {preview.block_reason or 'HIGH-risk operation is blocked.'}"
            )
            return False

        if not self.is_interactive():
            self.console.print(
                "[bold red]Security: Non-interactive stdin detected. Failing closed — approval denied.[/bold red]"
            )
            return False

        self.display_preview(preview)
        self.console.print("\n[bold]Do you approve this exact operation?[/bold]")
        self.console.print("  [green][y][/green] Approve")
        self.console.print("  [red][n][/red] Reject (default)")
        self.console.print("  [dim][c][/dim] Cancel")

        try:
            choice = self.input_fn("Your choice [y/N/c]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            self.console.print("\n[yellow]Approval cancelled.[/yellow]")
            return False
        except Exception:
            return False

        if choice in ("y", "yes"):
            return True
        return False


class RecommendationPresenter:
    """Formats Phase 12 ProjectCommandRecommendation objects using Rich."""

    def __init__(self, console: Console) -> None:
        self.console = console

    def show_recommendation(
        self,
        recommendation: ProjectCommandRecommendation,
        detection: Optional[ProjectDetectionResult] = None,
    ) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", justify="right")
        grid.add_column(style="white")

        grid.add_row("Detected Task:", f"[bold]{recommendation.detected_task.value}[/bold]")
        grid.add_row("Confidence:", f"{recommendation.confidence:.0%}")
        grid.add_row("Risk Level:", recommendation.risk_level.value)

        if recommendation.recommended_commands:
            primary = recommendation.recommended_commands[0]
            grid.add_row("Recommended Command:", f"[bold green]{primary.command}[/bold green]")
            grid.add_row("Working Directory:", primary.working_directory)
            grid.add_row("Evidence Source:", primary.evidence_source)
            grid.add_row("Evidence Category:", primary.evidence_category.value)
            grid.add_row("Explanation:", primary.explanation)
        elif recommendation.explanations:
            grid.add_row("Details:", "\n".join(recommendation.explanations))

        if recommendation.requires_clarification and recommendation.clarification_question:
            grid.add_row("Clarification Needed:", f"[bold yellow]{recommendation.clarification_question}[/bold yellow]")

        if recommendation.alternative_commands:
            alts = "\n".join(
                f"• {c.command}  [dim](in {c.working_directory})[/dim]"
                for c in recommendation.alternative_commands
            )
            grid.add_row("Alternatives:", alts)

        if recommendation.warnings:
            warns = "\n".join(f"• {w}" for w in recommendation.warnings)
            grid.add_row("Warnings:", f"[yellow]{warns}[/yellow]")

        self.console.print(
            Panel(
                grid,
                title="[bold cyan]Project Command Recommendation[/bold cyan]",
                border_style="cyan",
                box=box.ROUNDED,
            )
        )


class ExecutionResultPresenter:
    """Formats Phase 13.1 ProjectExecutionResult objects using Rich."""

    def __init__(self, console: Console) -> None:
        self.console = console

    def show_result(self, result: ProjectExecutionResult) -> None:
        status_colors = {
            ExecutionStatus.COMPLETED: "green",
            ExecutionStatus.FAILED: "red",
            ExecutionStatus.TIMED_OUT: "yellow",
            ExecutionStatus.REJECTED: "yellow",
            ExecutionStatus.BLOCKED: "red",
        }
        color = status_colors.get(result.status, "white")

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold", justify="right")
        grid.add_column(style="white")

        grid.add_row("Execution ID:", result.execution_id)
        grid.add_row("Status:", f"[bold {color}]{result.status.value}[/bold {color}]")
        grid.add_row("Command:", result.command)
        grid.add_row("Working Directory:", result.working_directory)
        grid.add_row("Exit Code:", str(result.exit_code) if result.exit_code is not None else "N/A")
        grid.add_row("Duration:", f"{result.duration_seconds:.3f}s")
        grid.add_row("Timed Out:", "YES" if result.timed_out else "NO")
        grid.add_row("Approval Verified:", "YES" if result.approval_verified else "NO")

        if result.output_truncated:
            grid.add_row("Output Truncated:", "[yellow]YES (truncated to bounded buffer)[/yellow]")
        if result.error_message:
            grid.add_row("Error:", f"[red]{result.error_message}[/red]")
        if result.warnings:
            grid.add_row("Warnings:", "\n".join(f"• {w}" for w in result.warnings))

        self.console.print(
            Panel(
                grid,
                title=f"[bold {color}]Execution Result: {result.status.value}[/bold {color}]",
                border_style=color,
                box=box.ROUNDED,
            )
        )

        if result.stdout:
            self.console.print(Panel(result.stdout, title="stdout", border_style="dim green", box=box.MINIMAL))
        if result.stderr:
            self.console.print(Panel(result.stderr, title="stderr", border_style="dim red", box=box.MINIMAL))


class DiagnosticPresenter:
    """Formats Phase 17 DebuggingReport objects using Rich."""

    def __init__(self, console: Console) -> None:
        self.console = console

    def show_report(self, report: DebuggingReport) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", justify="right")
        grid.add_column(style="white")

        grid.add_row("Diagnostic ID:", report.diagnostic_id)
        grid.add_row("Ecosystem:", report.classification.ecosystem)
        grid.add_row("Category:", f"[bold]{report.classification.category}[/bold]")
        grid.add_row("Error Type:", report.classification.error_type)
        grid.add_row("Confidence:", f"{report.classification.confidence:.0%}")

        if report.error_context.file_paths:
            grid.add_row("Files Referenced:", ", ".join(report.error_context.file_paths[:5]))

        if report.hypotheses:
            hyps = "\n".join(
                f"{h.rank}. [{h.confidence:.0%}] {h.description}\n   Verify: {h.verification_step}"
                for h in report.hypotheses
            )
            grid.add_row("Hypotheses (Inferred):", hyps)

        if report.evidence:
            ev_txt = "\n".join(
                f"• [{e.source_file}] {e.observed_summary}"
                for e in report.evidence
            )
            grid.add_row("Observed Evidence:", ev_txt)

        if report.recommendations:
            rec_txt = "\n".join(
                f"• [{r.category.value} | {r.risk_level}] {r.proposed_solution}"
                for r in report.recommendations
            )
            grid.add_row("Fix Recommendations:", rec_txt)

        if report.warnings:
            grid.add_row("Warnings:", f"[yellow]{chr(10).join(report.warnings)}[/yellow]")

        self.console.print(
            Panel(
                grid,
                title="[bold magenta]Error Diagnosis Report (Analysis Only)[/bold magenta]",
                border_style="magenta",
                box=box.ROUNDED,
            )
        )


class InteractiveTerminal:
    """Phase 14 Interactive Project-Aware Terminal Copilot."""

    def __init__(
        self,
        initial_project_root: Optional[Union[str, Path]] = None,
        console: Optional[Console] = None,
        history_file_path: Optional[Path] = None,
        input_fn: Optional[Callable[[str], str]] = None,
        stdin_stream: Optional[TextIO] = None,
        clipboard_fn: Optional[Callable[[str], bool]] = None,
        legacy_assistant: Optional[Any] = None,
    ) -> None:
        self.console = console or Console()
        self.input_fn = input_fn or input
        self.stdin_stream = stdin_stream
        self.clipboard_fn = clipboard_fn or self._default_copy_to_clipboard
        self.history_file_path = history_file_path or config.COMMAND_HISTORY_PATH
        self.history_manager = HistoryManager(self.history_file_path)

        self.context = ProjectContextManager()
        self.command_engine = ProjectCommandEngine()
        self.approval_handler = TrustedTerminalApproval(
            console=self.console,
            input_fn=self.input_fn,
            stdin_stream=self.stdin_stream,
        )
        self.execution_engine = ProjectExecutionEngine(
            history_file_path=self.history_file_path,
            user_approval_callback=self.approval_handler.confirm,
            require_trusted_callback=True,
        )
        self.rec_presenter = RecommendationPresenter(self.console)
        self.res_presenter = ExecutionResultPresenter(self.console)
        self.debugging_engine = DebuggingEngine()
        self.diag_presenter = DiagnosticPresenter(self.console)
        self.legacy_assistant = legacy_assistant

        self._active_preview: Optional[ExecutionPreview] = None
        self._should_exit: bool = False

        if initial_project_root is not None:
            self.context.select_project(initial_project_root)

    # --------------------------------------------------------------------------
    # Welcome & Help UI
    # --------------------------------------------------------------------------

    def show_welcome(self) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold yellow", justify="right")
        grid.add_column(style="white")

        grid.add_row("Assistant:", f"AI Terminal Assistant v{APP_VERSION}")
        if self.context.authorized_project_root and self.context.detection_result:
            det = self.context.detection_result
            proj_name = (
                self.context.analysis_result.project_name
                if self.context.analysis_result and self.context.analysis_result.project_name
                else self.context.authorized_project_root.name
            )
            tech = " / ".join(det.detected_languages + det.frameworks) or "Unknown"
            grid.add_row("Project:", f"[bold green]{proj_name}[/bold green]")
            grid.add_row("Type:", tech)
            grid.add_row("Directory:", str(self.context.authorized_project_root))
        else:
            grid.add_row("Directory:", str(Path.cwd()))
            grid.add_row("Project:", "[yellow]None selected (use /project <path> or /projects)[/yellow]")

        grid.add_row(
            "Commands:",
            "[cyan]/help[/cyan] • [cyan]/project[/cyan] • [cyan]/projects[/cyan] • [cyan]/status[/cyan] • [cyan]/history[/cyan] • [cyan]/clear[/cyan] • [cyan]/exit[/cyan] • [cyan]$ask <query>[/cyan]",
        )
        self.console.print(
            Panel(grid, title="[bold cyan]AI Terminal Assistant[/bold cyan]", border_style="cyan", box=box.DOUBLE)
        )

    def show_help(self) -> None:
        table = Table(title="Interactive Copilot Commands", box=box.ROUNDED, border_style="cyan")
        table.add_column("Command", style="bold yellow", width=22)
        table.add_column("Description", style="white")
        table.add_row("/help", "Display available commands and safety rules")
        table.add_row("/project [path]", "Show current project or switch to a new project directory")
        table.add_row("/projects", "Discover nearby project directories in bounded scope")
        table.add_row("/status", "Show current project, stack, and approval state")
        table.add_row("/history", "Display previous recommendations and executions")
        table.add_row("/debug [error]", "Diagnose terminal errors and stack traces (analysis-only)")
        table.add_row("/clear", "Clear the terminal screen without deleting history")
        table.add_row("/exit", "Exit the interactive assistant cleanly")
        table.add_row("$ask <query>", "Run legacy PowerShell assistant query workflow")
        table.add_row("<natural language>", "Ask about the active project (e.g. 'How do I run tests?')")
        self.console.print(table)

    def show_status(self) -> None:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold yellow", justify="right")
        table.add_column(style="white")

        if self.context.authorized_project_root and self.context.detection_result:
            det = self.context.detection_result
            table.add_row("Authorized Root:", str(self.context.authorized_project_root))
            table.add_row("Languages:", ", ".join(det.detected_languages) or "None")
            table.add_row("Frameworks:", ", ".join(det.frameworks) or "None")
            table.add_row("Package Managers:", ", ".join(det.package_managers) or "None")
        else:
            table.add_row("Authorized Root:", "[yellow]None[/yellow]")
        table.add_row("Active Preview:", self._active_preview.preview_id if self._active_preview else "None")
        table.add_row("Interactive Stdin:", "YES" if self.approval_handler.is_interactive() else "NO (fail-closed)")
        self.console.print(Panel(table, title="Assistant Status", border_style="green", box=box.ROUNDED))

    def show_history(self) -> None:
        records = self.history_manager.get_history()
        if not records:
            self.console.print("[dim]No history records yet.[/dim]")
            return
        table = Table(title="Command & Recommendation History", box=box.ROUNDED, border_style="dim cyan")
        table.add_column("Time", style="dim", width=19)
        table.add_column("Type", style="cyan", width=16)
        table.add_column("Command / Request", style="white")
        table.add_column("Status", style="bold", width=14)
        for rec in records[-20:]:
            ts = str(rec.get("timestamp", ""))[:19]
            entry_type = rec.get("entry_type") or rec.get("intent", "EXECUTION")
            cmd_txt = str(rec.get("command") or rec.get("user_request") or "")
            status = str(rec.get("execution_status") or rec.get("status") or "")
            table.add_row(ts, entry_type, cmd_txt, status)
        self.console.print(table)

    # --------------------------------------------------------------------------
    # Input Dispatch & End-to-End Project Workflow
    # --------------------------------------------------------------------------

    def handle_input(self, raw_input: str) -> Dict[str, Any]:
        """Processes a single user input line (slash command, $ask, or NL project query)."""
        text = (raw_input or "").strip()
        if not text:
            return {"action": "NOOP"}

        lower = text.lower()

        if lower in ("/exit", "$exit", "exit", "quit", "/quit", ":q"):
            self._should_exit = True
            self.console.print("[cyan]Exiting AI Terminal Assistant. Goodbye![/cyan]")
            return {"action": "EXIT"}

        if lower in ("/help", "$help", "help", "?"):
            self.show_help()
            return {"action": "HELP"}

        if lower in ("/clear", "$clear", "clear", "cls"):
            self.console.clear()
            return {"action": "CLEAR"}

        if lower in ("/status",):
            self.show_status()
            return {"action": "STATUS"}

        if lower == "/history" or lower in ("$history", "history"):
            self.show_history()
            return {"action": "HISTORY"}

        if lower == "/debug" or lower.startswith("/debug "):
            err_arg = text[6:].strip()
            if not err_arg:
                try:
                    err_arg = self.input_fn("Paste error or traceback to diagnose: ").strip()
                except (KeyboardInterrupt, EOFError):
                    return {"action": "CANCELLED"}
            if not err_arg:
                self.console.print("[yellow]No error text provided.[/yellow]")
                return {"action": "NOOP"}
            return self._handle_debug_request(err_arg)

        if lower == "/projects":
            base = self.context.authorized_project_root or Path.cwd()
            found = self.context.discover_nearby_projects(base)
            if not found:
                self.console.print(f"[yellow]No projects discovered under {base}.[/yellow]")
            else:
                table = Table(title=f"Nearby Projects ({base})", box=box.ROUNDED)
                table.add_column("Name", style="bold cyan")
                table.add_column("Path", style="white")
                table.add_column("Stack", style="green")
                for p in found:
                    table.add_row(p["name"], p["path"], ", ".join(p["languages"] + p["frameworks"]))
                self.console.print(table)
            return {"action": "PROJECTS", "projects": found}

        if lower == "/project" or lower.startswith("/project "):
            arg = text[8:].strip().strip('"').strip("'")
            if not arg:
                if self.context.authorized_project_root:
                    self.console.print(f"Active project root: [bold green]{self.context.authorized_project_root}[/bold green]")
                    return {"action": "PROJECT_SHOW", "project_root": str(self.context.authorized_project_root)}
                self.console.print("[yellow]No project selected. Use /project <directory>.[/yellow]")
                return {"action": "PROJECT_SHOW", "project_root": None}

            # Switching project invalidates any outstanding preview
            self._active_preview = None
            ok, err = self.context.select_project(arg)
            if not ok:
                self.console.print(f"[bold red]Project selection rejected:[/bold red] {err}")
                return {"action": "PROJECT_SWITCH", "success": False, "error": err}

            self.console.print(f"[bold green]Switched active project to:[/bold green] {self.context.authorized_project_root}")
            return {"action": "PROJECT_SWITCH", "success": True, "project_root": str(self.context.authorized_project_root)}

        if text.startswith("$ask"):
            query = text[4:].strip().strip('"').strip("'").strip()
            if not query:
                self.console.print("[yellow]Please provide a query after $ask.[/yellow]")
                return {"action": "LEGACY_ASK", "executed": False}
            if self.legacy_assistant is None:
                from app import AITerminalAssistant
                self.legacy_assistant = AITerminalAssistant(
                    workspace_dir=self.context.authorized_project_root or config.WORKSPACE_DIR,
                    console=self.console,
                    history_file_path=self.history_file_path,
                )
            op, val, exe = self.legacy_assistant.process_query(query)
            return {"action": "LEGACY_ASK", "operation": op, "validation": val, "execution": exe}

        # Natural-language debugging detection
        lower_req = text.lower()
        if any(
            kw in lower_req
            for kw in (
                "explain this error",
                "diagnose",
                "traceback",
                "stack trace",
                "compiler error",
                "why is my",
                "why is npm",
                "why does my",
                "failing to",
            )
        ):
            return self._handle_debug_request(text)

        # Natural-language project request
        return self._handle_project_request(text)

    def _handle_debug_request(self, error_text: str) -> Dict[str, Any]:
        """Runs Phase 17 DebuggingEngine and presents diagnosis without executing anything."""
        req = DebuggingRequest(
            error_text=error_text,
            project_root=str(self.context.authorized_project_root) if self.context.authorized_project_root else None,
        )
        report = self.debugging_engine.diagnose(
            request=req,
            detection_result=self.context.detection_result,
            analysis_result=self.context.analysis_result,
        )
        self.history_manager.log_entry({
            "entry_type": "DEBUG_DIAGNOSIS",
            "diagnostic_id": report.diagnostic_id,
            "project_root": report.project_root,
            "ecosystem": report.classification.ecosystem,
            "category": report.classification.category,
            "error_type": report.classification.error_type,
            "status": "DIAGNOSED",
            "timestamp": datetime.now().isoformat(),
        })
        self.diag_presenter.show_report(report)
        return {"action": "DEBUG_DIAGNOSIS", "report": report}

    def _handle_project_request(self, user_request: str) -> Dict[str, Any]:
        """Runs Phase 12 recommendation and optional Phase 13.1 human-approved execution."""
        if (
            self.context.authorized_project_root is None
            or self.context.detection_result is None
            or self.context.analysis_result is None
        ):
            self.console.print(
                "[yellow]No active project is selected. Use /project <path> or /projects to select one first.[/yellow]"
            )
            return {"action": "NO_PROJECT"}

        recommendation = self.command_engine.recommend(
            user_request=user_request,
            detection_result=self.context.detection_result,
            analysis_result=self.context.analysis_result,
            authorized_project_root=self.context.authorized_project_root,
        )

        # Log recommendation event (distinct from execution)
        self._log_recommendation(recommendation)
        self.rec_presenter.show_recommendation(recommendation, self.context.detection_result)

        if recommendation.requires_clarification or not recommendation.recommended_commands:
            return {"action": "RECOMMENDATION_ONLY", "recommendation": recommendation}

        # Ask user: Execute with approval, Show command, Copy command, or Cancel
        mode = self._prompt_action_mode()
        if mode == "s":
            cmd_txt = recommendation.recommended_commands[0].command
            self.console.print(f"\n[bold cyan]Command:[/bold cyan] {cmd_txt}")
            return {"action": "MANUAL_SHOW", "recommendation": recommendation, "command": cmd_txt}

        if mode == "c":
            cmd_txt = recommendation.recommended_commands[0].command
            copied = self.clipboard_fn(cmd_txt)
            if copied:
                self.console.print("[green]Command copied to clipboard (not executed).[/green]")
            else:
                self.console.print(f"[yellow]Clipboard unavailable. Command:[/yellow] {cmd_txt}")
            return {"action": "MANUAL_COPY", "recommendation": recommendation, "copied": copied}

        if mode != "e":
            self.console.print("[dim]Cancelled. No execution performed.[/dim]")
            return {"action": "CANCELLED", "recommendation": recommendation}

        # Execution requested: prepare bound preview & invoke trusted human approval
        preview = self.execution_engine.prepare_execution(
            recommendation=recommendation,
            authorized_project_root=self.context.authorized_project_root,
        )
        self._active_preview = preview

        if preview.is_blocked:
            self.console.print(f"[bold red]Execution Blocked:[/bold red] {preview.block_reason}")
            blocked_res = self.execution_engine.execute(preview, approval=None)
            self.res_presenter.show_result(blocked_res)
            self._active_preview = None
            return {"action": "EXECUTION", "preview": preview, "result": blocked_res}

        # Trusted interactive approval boundary (reads real stdin, never AI text)
        approval = self.execution_engine.authorize_preview(
            preview,
            user_confirm_callback=self.approval_handler.confirm,
        )
        result = self.execution_engine.execute(preview, approval)
        self.res_presenter.show_result(result)
        self._active_preview = None

        return {"action": "EXECUTION", "preview": preview, "approval": approval, "result": result}

    def _prompt_action_mode(self) -> str:
        """Prompts user to choose between executing with approval, manual show/copy, or cancel."""
        if not self.approval_handler.is_interactive():
            # Non-interactive stdin fails closed: never proceed to execution
            return "s"

        self.console.print("\n[bold]Choose an action:[/bold]")
        self.console.print("  [green][e][/green] Execute with approval")
        self.console.print("  [cyan][s][/cyan] Show command only (manual)")
        self.console.print("  [blue][c][/blue] Copy command (manual)")
        self.console.print("  [dim][n][/dim] Cancel (default)")
        try:
            choice = self.input_fn("Action [e/s/c/N]: ").strip().lower()
            return choice if choice in ("e", "s", "c", "n") else "n"
        except (KeyboardInterrupt, EOFError):
            return "n"
        except Exception:
            return "n"

    def _log_recommendation(self, rec: ProjectCommandRecommendation) -> None:
        primary_cmd = rec.recommended_commands[0].command if rec.recommended_commands else ""
        self.history_manager.log_entry({
            "entry_type": "RECOMMENDATION",
            "user_request": rec.user_request,
            "project_name": rec.project_name,
            "project_root": rec.project_root,
            "detected_task": rec.detected_task.value,
            "command": primary_cmd,
            "risk_level": rec.risk_level.value,
            "status": "RECOMMENDED",
            "timestamp": datetime.now().isoformat(),
        })

    @staticmethod
    def _default_copy_to_clipboard(text: str) -> bool:
        """Best-effort portable clipboard copy without invoking shell commands."""
        try:
            import tkinter as tk
            root = tk.Tk()
            root.withdraw()
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
            root.destroy()
            return True
        except Exception:
            return False

    def run(self) -> None:
        """Runs the interactive Phase 14 terminal loop."""
        self.show_welcome()
        while not self._should_exit:
            try:
                proj_label = (
                    self.context.authorized_project_root.name
                    if self.context.authorized_project_root
                    else "no-project"
                )
                line = self.input_fn(f"\n[{proj_label}] You > ")
                self.handle_input(line)
            except (KeyboardInterrupt, EOFError):
                self.console.print("\n[cyan]Exiting AI Terminal Assistant. Goodbye![/cyan]")
                break
            except Exception as exc:
                logger.exception("Interactive terminal error: %s", exc)
                self.console.print(f"[bold red]Error:[/bold red] {exc}")
