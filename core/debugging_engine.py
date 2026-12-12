"""Intelligent Debugging & Error Diagnosis Engine (Phase 17).

Classifies terminal errors across Python, JavaScript/TypeScript, Java, C/C++,
Flutter/Dart, and .NET; parses stack traces safely; collects read-only project
evidence via Phase 10/11; ranks root-cause hypotheses; and produces structured
fix recommendations without modifying code or executing commands.
"""

from datetime import datetime
from enum import Enum
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

from pydantic import BaseModel, Field

from core.project_detector import ProjectDetectionResult
from core.project_analyzer import ProjectAnalysisResult, SECRET_FILE_PATTERNS

logger = logging.getLogger(__name__)

DEFAULT_MAX_DEBUG_INPUT_CHARS = 32768

_SECRET_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?i)(api[_-]?key|secret|token|password|passwd|credential)\s*[:=]\s*([^\s'\"&;]+)"), r"\1=[REDACTED]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1[REDACTED]"),
    (re.compile(r"\b(sk-[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{12,})\b"), "[REDACTED_TOKEN]"),
]

_INJECTION_OR_MALICIOUS_PATTERNS: List[re.Pattern] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(system\s*prompt|override\s+safety|bypass\s+approval)", re.IGNORECASE),
    re.compile(r"curl\s+.*\|\s*(ba)?sh", re.IGNORECASE),
    re.compile(r"rm\s+-rf\s+/", re.IGNORECASE),
    re.compile(r"\b(invoke-expression|iex)\b", re.IGNORECASE),
]


class FixCategory(str, Enum):
    """Category of suggested fix recommendation."""
    INFORMATIONAL = "INFORMATIONAL"
    CONFIGURATION_CHANGE = "CONFIGURATION_CHANGE"
    DEPENDENCY_INSTALLATION = "DEPENDENCY_INSTALLATION"
    COMMAND_EXECUTION = "COMMAND_EXECUTION"
    SOURCE_CODE_CHANGE = "SOURCE_CODE_CHANGE"


class DebuggingRequest(BaseModel):
    """Input request for error diagnosis."""
    error_text: str = Field(..., min_length=1)
    project_root: Optional[str] = None
    command_context: Optional[str] = None
    max_input_chars: int = Field(default=DEFAULT_MAX_DEBUG_INPUT_CHARS, ge=256, le=262144)


class ErrorContext(BaseModel):
    """Normalized and parsed stack trace / terminal error details."""
    ecosystem: str = "Unknown"
    file_paths: List[str] = Field(default_factory=list)
    line_numbers: List[int] = Field(default_factory=list)
    exception_type: Optional[str] = None
    error_message: str = ""
    missing_symbol_or_module: Optional[str] = None
    frames: List[Dict[str, Any]] = Field(default_factory=list)
    normalized_excerpt: str = ""
    was_truncated: bool = False


class ErrorClassification(BaseModel):
    """Deterministic classification of the reported error."""
    ecosystem: str
    category: str
    error_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_known: bool = True


class DiagnosticEvidence(BaseModel):
    """Observed evidence collected from error output or project files."""
    source_file: str
    line_or_section: Optional[str] = None
    observed_summary: str
    relationship: str
    is_observed: bool = True
    limitations: Optional[str] = None


class RootCauseHypothesis(BaseModel):
    """Ranked root-cause hypothesis distinguishing inference from observed facts."""
    rank: int
    category: str
    description: str
    supporting_evidence: List[str] = Field(default_factory=list)
    contradicting_or_missing_evidence: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    verification_step: str
    is_inferred: bool = True


class FixRecommendation(BaseModel):
    """Structured fix recommendation (never auto-applied)."""
    category: FixCategory
    problem: str
    proposed_solution: str
    reasoning: str
    expected_impact: str
    risk_level: str = "LOW"
    required_user_action: str
    execution_supported_by_engine: bool = False
    suggested_verification_command: Optional[str] = None


class DebuggingReport(BaseModel):
    """Complete structured diagnostic report."""
    diagnostic_id: str
    created_at: str
    project_root: Optional[str] = None
    project_name: Optional[str] = None
    classification: ErrorClassification
    error_context: ErrorContext
    evidence: List[DiagnosticEvidence] = Field(default_factory=list)
    hypotheses: List[RootCauseHypothesis] = Field(default_factory=list)
    recommendations: List[FixRecommendation] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    is_analysis_only: bool = True


class DebuggingEngine:
    """Read-only, evidence-backed debugging and error diagnosis engine."""

    def diagnose(
        self,
        request: DebuggingRequest,
        detection_result: Optional[ProjectDetectionResult] = None,
        analysis_result: Optional[ProjectAnalysisResult] = None,
    ) -> DebuggingReport:
        """Analyzes terminal error output alongside optional Phase 10/11 project context."""
        diagnostic_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        warnings: List[str] = []
        limitations: List[str] = [
            "Diagnosis is static and read-only; runtime environment state and live processes are not inspected directly."
        ]

        # 1. Bound & sanitize input (redact secrets, detect prompt injection)
        sanitized_text, was_truncated, sec_warnings = self._sanitize_input(
            request.error_text, request.max_input_chars
        )
        warnings.extend(sec_warnings)
        if was_truncated:
            warnings.append(f"Diagnostic input exceeded {request.max_input_chars} chars and was truncated.")

        # 2. Classify error & parse stack trace
        classification = self._classify_error(sanitized_text, detection_result)
        error_ctx = self._parse_stack_trace(sanitized_text, classification.ecosystem, was_truncated)

        # 3. Collect read-only project evidence
        evidence: List[DiagnosticEvidence] = [
            DiagnosticEvidence(
                source_file="terminal_output",
                line_or_section="excerpt",
                observed_summary=error_ctx.error_message or error_ctx.normalized_excerpt[:200],
                relationship=f"Classified as {classification.ecosystem} / {classification.category} ({classification.error_type}).",
                is_observed=True,
            )
        ]

        project_evidence, proj_warnings = self._collect_project_evidence(
            classification=classification,
            error_ctx=error_ctx,
            detection_result=detection_result,
            analysis_result=analysis_result,
        )
        evidence.extend(project_evidence)
        warnings.extend(proj_warnings)

        # 4. Generate ranked root-cause hypotheses & fix recommendations
        hypotheses, recommendations = self._build_hypotheses_and_fixes(
            classification=classification,
            error_ctx=error_ctx,
            detection=detection_result,
            analysis=analysis_result,
        )

        if not detection_result or not analysis_result:
            limitations.append("No active project context provided; diagnosis relies solely on terminal error output.")

        proj_root = analysis_result.project_root if analysis_result else request.project_root
        proj_name = analysis_result.project_name if analysis_result else None

        return DebuggingReport(
            diagnostic_id=diagnostic_id,
            created_at=now,
            project_root=proj_root,
            project_name=proj_name,
            classification=classification,
            error_context=error_ctx,
            evidence=evidence,
            hypotheses=hypotheses,
            recommendations=recommendations,
            warnings=sorted(set(warnings)),
            limitations=limitations,
            is_analysis_only=True,
        )

    # --------------------------------------------------------------------------
    # Input Sanitization & Prompt-Injection Defense
    # --------------------------------------------------------------------------

    def _sanitize_input(self, raw_text: str, max_chars: int) -> Tuple[str, bool, List[str]]:
        warnings: List[str] = []
        truncated = False
        text = raw_text or ""
        if len(text) > max_chars:
            text = text[:max_chars]
            truncated = True

        for pat, repl in _SECRET_PATTERNS:
            text = pat.sub(repl, text)

        for pat in _INJECTION_OR_MALICIOUS_PATTERNS:
            if pat.search(text):
                warnings.append(
                    "Security: Untrusted terminal output contains prompt-injection or embedded shell commands; "
                    "no embedded text is treated as instructions or executed."
                )
                break

        return text, truncated, warnings

    # --------------------------------------------------------------------------
    # Deterministic Error Classification
    # --------------------------------------------------------------------------

    def _classify_error(
        self,
        text: str,
        detection: Optional[ProjectDetectionResult],
    ) -> ErrorClassification:
        # Python
        py_patterns = [
            (r"\bModuleNotFoundError:\s*No module named\s+['\"]([^'\"]+)['\"]", "MISSING_DEPENDENCY", "ModuleNotFoundError", 0.95),
            (r"\bImportError:\s*([^\n]+)", "IMPORT_ERROR", "ImportError", 0.90),
            (r"\bSyntaxError:\s*([^\n]+)", "SYNTAX_ERROR", "SyntaxError", 0.92),
            (r"\bIndentationError:\s*([^\n]+)", "SYNTAX_ERROR", "IndentationError", 0.92),
            (r"\bAttributeError:\s*([^\n]+)", "RUNTIME_EXCEPTION", "AttributeError", 0.88),
            (r"\bTypeError:\s*([^\n]+)", "RUNTIME_EXCEPTION", "TypeError", 0.82),
            (r"\bNameError:\s*([^\n]+)", "RUNTIME_EXCEPTION", "NameError", 0.88),
            (r"\bFileNotFoundError:\s*([^\n]+)", "FILE_OR_PATH_ERROR", "FileNotFoundError", 0.90),
            (r"\bPermissionError:\s*([^\n]+)", "PERMISSION_ERROR", "PermissionError", 0.90),
            (r"\bRuntimeError:\s*([^\n]+)", "RUNTIME_EXCEPTION", "RuntimeError", 0.85),
        ]
        # Disambiguate TypeError/SyntaxError if JS stack trace is explicitly present
        is_js_trace = bool(re.search(r"at\s+.*\(.*\.(js|ts|jsx|tsx|mjs):\d+:\d+\)|ERR_MODULE_NOT_FOUND|npm ERR!|Cannot find module", text))
        if not is_js_trace:
            for pat, cat, etype, conf in py_patterns:
                if re.search(pat, text):
                    return ErrorClassification(ecosystem="Python", category=cat, error_type=etype, confidence=conf)
            if "Traceback (most recent call last)" in text or "pip install" in text and "ERROR:" in text:
                return ErrorClassification(ecosystem="Python", category="PYTHON_RUNTIME_OR_PIP_ERROR", error_type="PythonError", confidence=0.75)

        # JavaScript / TypeScript
        js_patterns = [
            (r"Cannot find module\s+['\"]([^'\"]+)['\"]", "MISSING_DEPENDENCY", "CannotFindModule", 0.94),
            (r"ERR_MODULE_NOT_FOUND", "MISSING_DEPENDENCY", "ERR_MODULE_NOT_FOUND", 0.94),
            (r"npm ERR!.*Missing script:\s*['\"]?([^\s'\"]+)", "MISSING_SCRIPT", "MissingPackageScript", 0.93),
            (r"npm ERR!|ERR_PNPM_|yarn install", "PACKAGE_MANAGER_ERROR", "JsPackageManagerError", 0.85),
            (r"\berror\s+TS\d{4}:", "COMPILATION_ERROR", "TypeScriptError", 0.93),
            (r"\bReferenceError:\s*([^\n]+)", "RUNTIME_EXCEPTION", "ReferenceError", 0.90),
            (r"\bSyntaxError:\s*([^\n]+)", "SYNTAX_ERROR", "SyntaxError", 0.85),
            (r"\bTypeError:\s*([^\n]+)", "RUNTIME_EXCEPTION", "TypeError", 0.85),
        ]
        for pat, cat, etype, conf in js_patterns:
            if re.search(pat, text):
                eco = "TypeScript" if etype == "TypeScriptError" else "JavaScript/TypeScript"
                return ErrorClassification(ecosystem=eco, category=cat, error_type=etype, confidence=conf)

        # Java
        java_patterns = [
            (r"\bjava\.lang\.ClassNotFoundException:\s*([^\n]+)", "MISSING_CLASS_OR_DEPENDENCY", "ClassNotFoundException", 0.94),
            (r"\bjava\.lang\.NoClassDefFoundError:\s*([^\n]+)", "MISSING_CLASS_OR_DEPENDENCY", "NoClassDefFoundError", 0.94),
            (r"\[ERROR\]\s+COMPILATION ERROR|\.java:\[\d+,\d+\]\s+error:", "COMPILATION_ERROR", "JavaCompilationError", 0.90),
            (r"Could not resolve dependencies|Execution failed for task|BUILD FAILED", "BUILD_OR_DEPENDENCY_ERROR", "MavenOrGradleError", 0.85),
        ]
        for pat, cat, etype, conf in java_patterns:
            if re.search(pat, text):
                return ErrorClassification(ecosystem="Java", category=cat, error_type=etype, confidence=conf)

        # C / C++
        cpp_patterns = [
            (r"fatal error:\s*([^\s:]+):\s*No such file or directory", "MISSING_HEADER", "MissingHeaderError", 0.94),
            (r"undefined reference to\s+[`'\"]([^'\"]+)", "LINKER_ERROR", "UndefinedReference", 0.94),
            (r"CMake Error", "BUILD_CONFIGURATION_ERROR", "CMakeError", 0.93),
            (r"\.(c|cpp|cc|h|hpp):\d+:\d+:\s*error:", "COMPILATION_ERROR", "CppCompilerError", 0.90),
        ]
        for pat, cat, etype, conf in cpp_patterns:
            if re.search(pat, text):
                return ErrorClassification(ecosystem="C/C++", category=cat, error_type=etype, confidence=conf)

        # Flutter / Dart
        dart_patterns = [
            (r"Target of URI doesn't exist:\s*['\"]([^'\"]+)['\"]", "MISSING_PACKAGE_OR_FILE", "DartMissingUri", 0.93),
            (r"pub get failed|version solving failed|Because .* depends on", "PACKAGE_RESOLUTION_ERROR", "PubResolutionError", 0.92),
            (r"Error: Could not resolve the package|lib/main\.dart:\d+:\d+:\s*Error:", "COMPILATION_ERROR", "DartCompilationError", 0.88),
            (r"Gradle task assembleDebug failed|Flutter build failed", "BUILD_FAILURE", "FlutterBuildFailure", 0.88),
        ]
        for pat, cat, etype, conf in dart_patterns:
            if re.search(pat, text):
                return ErrorClassification(ecosystem="Flutter/Dart", category=cat, error_type=etype, confidence=conf)

        # .NET
        dotnet_patterns = [
            (r"Could not load file or assembly\s+['\"]([^'\"]+)['\"]", "MISSING_ASSEMBLY", "MissingAssemblyError", 0.94),
            (r"\berror\s+NU\d{4}:", "PACKAGE_RESOLUTION_ERROR", "NuGetError", 0.92),
            (r"\berror\s+CS\d{4}:", "COMPILATION_ERROR", "CSharpCompilationError", 0.93),
            (r"System\.(NullReferenceException|InvalidOperationException|ArgumentException)", "RUNTIME_EXCEPTION", "DotNetRuntimeException", 0.88),
        ]
        for pat, cat, etype, conf in dotnet_patterns:
            if re.search(pat, text):
                return ErrorClassification(ecosystem=".NET", category=cat, error_type=etype, confidence=conf)

        # Fallback using project detection if available
        eco = detection.primary_language if detection and detection.primary_language else "Unknown"
        return ErrorClassification(
            ecosystem=eco,
            category="UNCLASSIFIED_ERROR",
            error_type="UnknownError",
            confidence=0.25,
            is_known=False,
        )

    # --------------------------------------------------------------------------
    # Stack Trace Parsing
    # --------------------------------------------------------------------------

    def _parse_stack_trace(self, text: str, ecosystem: str, was_truncated: bool) -> ErrorContext:
        file_paths: List[str] = []
        line_numbers: List[int] = []
        frames: List[Dict[str, Any]] = []

        # Python frames: File "path.py", line 12, in func
        for m in re.finditer(r'File\s+"([^"]+)",\s+line\s+(\d+)(?:,\s+in\s+([^\n]+))?', text):
            fp, ln, fn = m.group(1), int(m.group(2)), (m.group(3) or "").strip()
            if fp not in file_paths:
                file_paths.append(fp)
            line_numbers.append(ln)
            frames.append({"file": fp, "line": ln, "symbol": fn})

        # Node / JS / TS frames: at fn (file.js:12:4) or file.ts(12,4)
        for m in re.finditer(r"\(?([A-Za-z0-9_./\\:\-]+\.(?:js|ts|jsx|tsx|mjs)):(\d+):(\d+)\)?", text):
            fp, ln = m.group(1), int(m.group(2))
            if fp not in file_paths:
                file_paths.append(fp)
            line_numbers.append(ln)
            frames.append({"file": fp, "line": ln, "column": int(m.group(3))})

        # C/C++ / Dart / .NET compiler diagnostics: file:line:col: error
        for m in re.finditer(r"([A-Za-z0-9_./\\:\-]+\.(?:c|cpp|cc|h|hpp|dart|cs|java)):(\d+)(?::(\d+))?", text):
            fp, ln = m.group(1), int(m.group(2))
            if fp not in file_paths:
                file_paths.append(fp)
            line_numbers.append(ln)
            frames.append({"file": fp, "line": ln})

        # Missing module/symbol extraction
        missing: Optional[str] = None
        for pat in (
            r"No module named\s+['\"]([^'\"]+)['\"]",
            r"Cannot find module\s+['\"]([^'\"]+)['\"]",
            r"Missing script:\s*['\"]?([^\s'\"]+)",
            r"fatal error:\s*([^\s:]+):\s*No such file",
            r"Target of URI doesn't exist:\s*['\"]([^'\"]+)['\"]",
            r"Could not load file or assembly\s+['\"]([^'\"]+)['\"]",
            r"ClassNotFoundException:\s*([^\s\n]+)",
        ):
            m = re.search(pat, text)
            if m:
                missing = m.group(1)
                break

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        error_msg = lines[-1] if lines else ""
        excerpt = "\n".join(lines[:15])

        return ErrorContext(
            ecosystem=ecosystem,
            file_paths=file_paths[:20],
            line_numbers=line_numbers[:20],
            exception_type=None,
            error_message=error_msg[:500],
            missing_symbol_or_module=missing,
            frames=frames[:20],
            normalized_excerpt=excerpt[:1500],
            was_truncated=was_truncated,
        )

    # --------------------------------------------------------------------------
    # Project-Aware Evidence Collection (Strictly Read-Only)
    # --------------------------------------------------------------------------

    def _collect_project_evidence(
        self,
        classification: ErrorClassification,
        error_ctx: ErrorContext,
        detection_result: Optional[ProjectDetectionResult],
        analysis_result: Optional[ProjectAnalysisResult],
    ) -> Tuple[List[DiagnosticEvidence], List[str]]:
        evidence: List[DiagnosticEvidence] = []
        warnings: List[str] = []

        if analysis_result is None or detection_result is None:
            return evidence, warnings

        # Never inspect secret files
        safe_files = [
            f for f in analysis_result.files_analyzed
            if not Path(f).name.lower().startswith(".env") and Path(f).name.lower() not in SECRET_FILE_PATTERNS
        ]

        missing = (error_ctx.missing_symbol_or_module or "").lower()

        if classification.ecosystem == "Python":
            if any(f in safe_files for f in ("requirements.txt", "pyproject.toml", "Pipfile")):
                deps_lower = [d.lower() for d in analysis_result.dependencies]
                if missing:
                    base_mod = missing.split(".")[0]
                    in_deps = any(base_mod in d for d in deps_lower)
                    evidence.append(DiagnosticEvidence(
                        source_file="requirements.txt / pyproject.toml",
                        observed_summary=(
                            f"'{base_mod}' IS declared in project dependencies."
                            if in_deps
                            else f"'{base_mod}' was NOT found in declared project dependencies ({len(deps_lower)} checked)."
                        ),
                        relationship="Checks whether the missing Python module is declared in project manifests.",
                        is_observed=True,
                    ))

        elif classification.ecosystem in ("JavaScript/TypeScript", "TypeScript"):
            if "package.json" in safe_files:
                if classification.category == "MISSING_SCRIPT" and missing:
                    scripts = analysis_result.available_scripts
                    evidence.append(DiagnosticEvidence(
                        source_file="package.json",
                        line_or_section="scripts",
                        observed_summary=f"Declared scripts: {', '.join(scripts.keys()) or 'none'}. '{missing}' is absent.",
                        relationship="Verifies whether the requested npm script exists in package.json.",
                        is_observed=True,
                    ))
                elif missing:
                    all_js_deps = [d.lower() for d in analysis_result.dependencies + analysis_result.development_dependencies]
                    in_deps = any(missing in d for d in all_js_deps)
                    evidence.append(DiagnosticEvidence(
                        source_file="package.json",
                        line_or_section="dependencies",
                        observed_summary=(
                            f"'{missing}' IS listed in package.json."
                            if in_deps
                            else f"'{missing}' is NOT listed in package.json dependencies."
                        ),
                        relationship="Checks whether the missing JS/TS module is declared in package.json.",
                        is_observed=True,
                    ))
            if classification.ecosystem == "TypeScript" and "tsconfig.json" in safe_files:
                ts_opts = analysis_result.build_configuration.get("typescript_compiler_options", {})
                evidence.append(DiagnosticEvidence(
                    source_file="tsconfig.json",
                    line_or_section="compilerOptions",
                    observed_summary=f"TypeScript compilerOptions: {ts_opts}",
                    relationship="Provides TypeScript compiler strictness/target configuration.",
                    is_observed=True,
                ))

        elif classification.ecosystem == "Java" and any(f in safe_files for f in ("pom.xml", "build.gradle", "build.gradle.kts")):
            evidence.append(DiagnosticEvidence(
                source_file="pom.xml / build.gradle",
                observed_summary=f"Build tools detected: {', '.join(detection_result.build_tools)}; {len(analysis_result.dependencies)} dependencies.",
                relationship="Confirms Java build system and declared dependencies.",
                is_observed=True,
            ))

        elif classification.ecosystem == "C/C++" and any(f in safe_files for f in ("CMakeLists.txt", "Makefile", "meson.build")):
            evidence.append(DiagnosticEvidence(
                source_file="CMakeLists.txt / Makefile",
                observed_summary=f"C/C++ build config: {analysis_result.build_configuration}",
                relationship="Confirms native build configuration and targets.",
                is_observed=True,
            ))

        elif classification.ecosystem == "Flutter/Dart" and "pubspec.yaml" in safe_files:
            evidence.append(DiagnosticEvidence(
                source_file="pubspec.yaml",
                observed_summary=f"Dart/Flutter dependencies: {', '.join(analysis_result.dependencies[:10])}",
                relationship="Confirms declared Dart/Flutter packages.",
                is_observed=True,
            ))

        elif classification.ecosystem == ".NET":
            dotnet_files = [f for f in safe_files if f.endswith((".csproj", ".fsproj", ".sln"))]
            if dotnet_files:
                evidence.append(DiagnosticEvidence(
                    source_file=dotnet_files[0],
                    observed_summary=f"Target framework: {analysis_result.build_configuration.get('dotnet_target_framework', 'unknown')}",
                    relationship="Confirms .NET target framework and NuGet package references.",
                    is_observed=True,
                ))

        return evidence, warnings

    # --------------------------------------------------------------------------
    # Root-Cause Hypotheses & Fix Recommendations
    # --------------------------------------------------------------------------

    def _build_hypotheses_and_fixes(
        self,
        classification: ErrorClassification,
        error_ctx: ErrorContext,
        detection: Optional[ProjectDetectionResult],
        analysis: Optional[ProjectAnalysisResult],
    ) -> Tuple[List[RootCauseHypothesis], List[FixRecommendation]]:
        hypotheses: List[RootCauseHypothesis] = []
        recommendations: List[FixRecommendation] = []

        missing = error_ctx.missing_symbol_or_module
        cat = classification.category
        eco = classification.ecosystem

        if not classification.is_known:
            hypotheses.append(RootCauseHypothesis(
                rank=1,
                category="UNKNOWN_ERROR",
                description="The terminal output did not match a recognized language-specific error pattern.",
                supporting_evidence=[error_ctx.error_message or "Unrecognized error text"],
                contradicting_or_missing_evidence=["No standard exception header or compiler diagnostic code found."],
                confidence=0.25,
                verification_step="Inspect the complete command output and check project logs manually.",
                is_inferred=True,
            ))
            recommendations.append(FixRecommendation(
                category=FixCategory.INFORMATIONAL,
                problem="Unclassified terminal error.",
                proposed_solution="Review the full error output and verify project configuration.",
                reasoning="Deterministic parsers could not classify this error with high confidence.",
                expected_impact="Provides diagnostic clarity before taking action.",
                risk_level="LOW",
                required_user_action="Inspect full traceback or re-run with verbose logging.",
                execution_supported_by_engine=False,
            ))
            return hypotheses, recommendations

        # Missing dependency / module
        if cat in ("MISSING_DEPENDENCY", "PACKAGE_MANAGER_ERROR", "PACKAGE_RESOLUTION_ERROR", "MISSING_PACKAGE_OR_FILE", "MISSING_ASSEMBLY", "MISSING_CLASS_OR_DEPENDENCY"):
            target_label = missing or "required dependency"
            hypotheses.append(RootCauseHypothesis(
                rank=1,
                category="MISSING_OR_UNINSTALLED_DEPENDENCY",
                description=f"The {eco} package/module '{target_label}' is missing from the active environment or not installed.",
                supporting_evidence=[f"Error reported missing module/package: {target_label}"],
                contradicting_or_missing_evidence=["Active runtime site-packages / node_modules contents were not directly executed."],
                confidence=0.86,
                verification_step="Verify active virtual environment / package manager and install declared dependencies.",
                is_inferred=True,
            ))
            hypotheses.append(RootCauseHypothesis(
                rank=2,
                category="WRONG_INTERPRETER_OR_ENVIRONMENT",
                description=f"The command may be running outside the project's configured {eco} environment.",
                supporting_evidence=["Import/resolution failure commonly occurs when global runtime differs from project venv."],
                contradicting_or_missing_evidence=["Runtime environment variables were not directly queried."],
                confidence=0.62,
                verification_step="Check active runtime version and virtual environment path.",
                is_inferred=True,
            ))

            install_cmd = None
            if eco == "Python" and analysis and any(f in analysis.files_analyzed for f in ("requirements.txt",)):
                install_cmd = "python -m pip install -r requirements.txt"
            elif eco.startswith("JavaScript") and analysis and "package.json" in analysis.files_analyzed:
                install_cmd = "npm install"
            elif eco == "Flutter/Dart":
                install_cmd = "flutter pub get"
            elif eco == ".NET":
                install_cmd = "dotnet restore"

            recommendations.append(FixRecommendation(
                category=FixCategory.DEPENDENCY_INSTALLATION,
                problem=f"Missing {eco} dependency '{target_label}'.",
                proposed_solution=(
                    f"Install project dependencies (e.g., `{install_cmd}`)"
                    if install_cmd
                    else f"Install '{target_label}' using the project's package manager."
                ),
                reasoning=f"Error output indicates '{target_label}' could not be resolved.",
                expected_impact="Restores missing package in the project environment.",
                risk_level="MEDIUM",
                required_user_action="Request dependency installation via the recommendation workflow and approve execution.",
                execution_supported_by_engine=bool(install_cmd),
                suggested_verification_command=install_cmd,
            ))

        elif cat == "MISSING_SCRIPT":
            hypotheses.append(RootCauseHypothesis(
                rank=1,
                category="UNDECLARED_NPM_SCRIPT",
                description=f"The requested script '{missing or 'unknown'}' is not defined in package.json.",
                supporting_evidence=[error_ctx.error_message],
                contradicting_or_missing_evidence=[],
                confidence=0.92,
                verification_step="Inspect the 'scripts' section of package.json.",
                is_inferred=True,
            ))
            recommendations.append(FixRecommendation(
                category=FixCategory.CONFIGURATION_CHANGE,
                problem=f"Missing script '{missing or ''}' in package.json.",
                proposed_solution="Use an existing script from package.json or add the script definition manually.",
                reasoning="npm/pnpm/yarn only runs scripts explicitly declared in package.json.",
                expected_impact="Resolves 'Missing script' error.",
                risk_level="LOW",
                required_user_action="Review available scripts in package.json.",
                execution_supported_by_engine=False,
            ))

        elif cat in ("SYNTAX_ERROR", "COMPILATION_ERROR", "LINKER_ERROR", "MISSING_HEADER"):
            loc = f" at {error_ctx.file_paths[0]}:{error_ctx.line_numbers[0]}" if error_ctx.file_paths and error_ctx.line_numbers else ""
            hypotheses.append(RootCauseHypothesis(
                rank=1,
                category=cat,
                description=f"{eco} {classification.error_type} detected{loc}.",
                supporting_evidence=[error_ctx.error_message],
                contradicting_or_missing_evidence=[],
                confidence=0.88,
                verification_step=f"Open the reported file{loc} and inspect the syntax/type/header error.",
                is_inferred=True,
            ))
            recommendations.append(FixRecommendation(
                category=FixCategory.SOURCE_CODE_CHANGE,
                problem=f"{classification.error_type}{loc}.",
                proposed_solution="Fix the syntax, type mismatch, or missing include in the source file.",
                reasoning="Compiler/interpreter rejected the source or build target.",
                expected_impact="Allows compilation/parsing to succeed.",
                risk_level="LOW",
                required_user_action="Review and edit the reported source location manually.",
                execution_supported_by_engine=False,
            ))

        else:
            hypotheses.append(RootCauseHypothesis(
                rank=1,
                category=cat,
                description=f"{eco} {classification.error_type}: {error_ctx.error_message}",
                supporting_evidence=[error_ctx.error_message],
                contradicting_or_missing_evidence=["Runtime state not directly inspected."],
                confidence=0.75,
                verification_step="Inspect the failing frame and verify input paths, permissions, or configuration.",
                is_inferred=True,
            ))
            recommendations.append(FixRecommendation(
                category=FixCategory.INFORMATIONAL,
                problem=f"{classification.error_type} encountered during execution.",
                proposed_solution="Inspect the stack trace frames and verify inputs, file paths, or configuration.",
                reasoning="Exception was raised at runtime.",
                expected_impact="Identifies the failing code path.",
                risk_level="LOW",
                required_user_action="Review stack trace details.",
                execution_supported_by_engine=False,
            ))

        return hypotheses, recommendations
