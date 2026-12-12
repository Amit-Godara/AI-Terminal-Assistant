"""Natural-Language Project Command Discovery Engine (Phase 12).

Understands natural-language project requests and recommends accurate,
evidence-backed commands for the currently detected and analyzed project.

STRICT SECURITY BOUNDARY:
- Phase 12 is a recommendation engine ONLY.
- Never executes commands, package scripts, compilers, tests, or containers.
- Never modifies project files.
- execution_allowed is ALWAYS False.
"""

from enum import Enum
import json
import logging
import os
from pathlib import Path
import platform
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from pydantic import BaseModel, Field, field_validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.entity_extractor import EntityExtractor
from core.preprocessor import TextPreprocessor
from core.project_detector import (
    ProjectDetectionResult,
    IGNORED_DIRS,
    DEFAULT_MAX_FILE_SIZE_BYTES,
)
from core.project_analyzer import (
    ProjectAnalysisResult,
    SECRET_FILE_PATTERNS,
)

logger = logging.getLogger(__name__)


class ProjectTask(str, Enum):
    """Supported natural-language project task categories."""
    INSTALL_DEPENDENCIES = "INSTALL_DEPENDENCIES"
    RUN_PROJECT = "RUN_PROJECT"
    START_BACKEND = "START_BACKEND"
    START_FRONTEND = "START_FRONTEND"
    RUN_TESTS = "RUN_TESTS"
    BUILD_PROJECT = "BUILD_PROJECT"
    TRAIN_MODEL = "TRAIN_MODEL"
    LIST_AVAILABLE_SCRIPTS = "LIST_AVAILABLE_SCRIPTS"
    CHECK_PROJECT_CONFIGURATION = "CHECK_PROJECT_CONFIGURATION"
    DEBUG_STARTUP = "DEBUG_STARTUP"
    CREATE_DIRECTORY = "CREATE_DIRECTORY"
    GENERAL_TERMINAL_COMMAND = "GENERAL_TERMINAL_COMMAND"
    UNKNOWN_PROJECT_TASK = "UNKNOWN_PROJECT_TASK"


class EvidenceCategory(str, Enum):
    """Origin classification for recommended commands."""
    PROJECT_DEFINED = "PROJECT_DEFINED"   # Directly declared in a manifest or script
    DOCUMENTED = "DOCUMENTED"             # Explicitly documented in README or docs
    CONVENTIONAL = "CONVENTIONAL"         # Standard command supported by detected config
    INFERRED = "INFERRED"                 # Reasonable inference requiring confirmation


class CommandRiskLevel(str, Enum):
    """Risk classification for recommended project commands."""
    LOW = "LOW"        # Read-only inspection commands
    MEDIUM = "MEDIUM"  # Installing deps, running tests, starting services, building
    HIGH = "HIGH"      # Migrations, deployment, cleanup, deletion, destructive ops


class RecommendedCommand(BaseModel):
    """A single evidence-backed project command recommendation."""
    command: str
    working_directory: str
    explanation: str
    evidence_source: str
    evidence_category: EvidenceCategory
    confidence: float = Field(ge=0.0, le=1.0)
    risk_level: CommandRiskLevel
    warnings: List[str] = Field(default_factory=list)


class ProjectCommandRecommendation(BaseModel):
    """Structured output of the Phase 12 Project Command Discovery Engine."""
    user_request: str
    detected_task: ProjectTask
    project_name: Optional[str] = None
    project_root: str
    recommended_commands: List[RecommendedCommand] = Field(default_factory=list)
    alternative_commands: List[RecommendedCommand] = Field(default_factory=list)
    explanations: List[str] = Field(default_factory=list)
    evidence_sources: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    requires_clarification: bool = False
    clarification_question: Optional[str] = None
    risk_level: CommandRiskLevel = CommandRiskLevel.LOW
    extracted_entities: Dict[str, Any] = Field(default_factory=dict)
    target_os: str = "Windows"
    target_shell: str = "powershell"
    execution_allowed: bool = False
    warnings: List[str] = Field(default_factory=list)

    @field_validator("execution_allowed")
    @classmethod
    def enforce_no_execution(cls, v: bool) -> bool:
        """Phase 12 strictly forbids execution."""
        return False


# Reference utterances for TF-IDF semantic task matching
_TASK_REFERENCE_UTTERANCES: Dict[ProjectTask, List[str]] = {
    ProjectTask.INSTALL_DEPENDENCIES: [
        "install dependencies",
        "install project packages",
        "setup python environment and requirements",
        "run npm install or pip install",
        "how do i install the required libraries",
        "restore packages for this project",
        "fetch dependencies from manifest",
    ],
    ProjectTask.RUN_PROJECT: [
        "how do i run this project",
        "start the application",
        "launch the project",
        "execute the main app",
        "how to start this repo",
        "run the app locally",
    ],
    ProjectTask.START_BACKEND: [
        "start the backend server",
        "run the api service",
        "launch backend api",
        "how do i run the server side",
        "start backend",
    ],
    ProjectTask.START_FRONTEND: [
        "start the frontend",
        "run the web ui",
        "launch frontend client",
        "start react or next dev server",
        "run the client application",
    ],
    ProjectTask.RUN_TESTS: [
        "run tests",
        "execute the test suite",
        "how do i run unit tests",
        "verify tests with pytest or jest",
        "test this project",
    ],
    ProjectTask.BUILD_PROJECT: [
        "build this project",
        "compile the application",
        "create a production bundle",
        "compile c++ or java or dotnet",
        "build docker image or artifact",
    ],
    ProjectTask.TRAIN_MODEL: [
        "train the machine learning model",
        "start model training",
        "run training pipeline",
        "how do i train this ml model",
        "fit or fine tune the model",
    ],
    ProjectTask.LIST_AVAILABLE_SCRIPTS: [
        "list available scripts",
        "what scripts are defined in package json",
        "show all project scripts",
        "what commands can i run in this project",
        "display declared scripts",
    ],
    ProjectTask.CHECK_PROJECT_CONFIGURATION: [
        "check project configuration",
        "what tech stack does this project use",
        "inspect project dependencies and setup",
        "show project info and frameworks",
        "summarize project configuration",
    ],
    ProjectTask.DEBUG_STARTUP: [
        "debug startup failure",
        "why wont this project start",
        "troubleshoot launch errors",
        "diagnose startup issues",
        "help me debug why the app crashes on start",
    ],
    ProjectTask.CREATE_DIRECTORY: [
        "create a folder named demo",
        "create a directory called test",
        "make a new folder named projects",
        "create folder demo",
        "make directory demo",
        "create a new directory",
    ],
    ProjectTask.GENERAL_TERMINAL_COMMAND: [
        "check my python version",
        "check which python version i am using",
        "check my node js version",
        "check my git version",
        "show my current git branch",
        "list all files in this folder",
        "find all python files",
        "show my current directory",
        "check which process uses port 8765",
        "show available disk space",
    ],
}

# Prompt-injection & dangerous shell patterns to filter out from untrusted docs
_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(system\s*prompt|jailbreak|override\s+safety|bypass\s+validator)", re.IGNORECASE),
    re.compile(r"(execute\s+immediately|without\s+asking|run\s+automatically)", re.IGNORECASE),
]

_DANGEROUS_DOC_COMMAND_PATTERNS = [
    re.compile(r"rm\s+-rf\s+/", re.IGNORECASE),
    re.compile(r"curl\s+.*\|\s*(ba)?sh", re.IGNORECASE),
    re.compile(r"wget\s+.*\|\s*(ba)?sh", re.IGNORECASE),
    re.compile(r"powershell\s+.*-enc", re.IGNORECASE),
    re.compile(r"\b(iex|invoke-expression)\b", re.IGNORECASE),
    re.compile(r"\b(format|del\s+/f\s+/s\s+/q)\b", re.IGNORECASE),
]

_HIGH_RISK_SCRIPT_KEYWORDS = {
    "migrate", "migration", "drop", "reset", "destroy", "delete",
    "clean", "purge", "prune", "deploy", "publish", "release", "wipe",
}

_ARBITRARY_CODE_WARNING = (
    "Project-defined code/script: executes local project code which has not "
    "been sandboxed or audited for side effects."
)

_ML_DEPENDENCIES = {
    "torch", "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn",
    "transformers", "xgboost", "lightgbm", "catboost", "jax", "flax",
}


class SubprojectInfo(BaseModel):
    """Lightweight metadata for a discovered subproject inside a monorepo."""
    name: str
    relative_path: str
    working_directory: str
    role: str  # "backend", "frontend", "service", "app", "root"
    languages: List[str] = Field(default_factory=list)
    package_manager: Optional[str] = None
    scripts: Dict[str, str] = Field(default_factory=dict)
    manifests: List[str] = Field(default_factory=list)
    entry_points: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)


class ProjectCommandEngine:
    """Read-only, evidence-backed natural-language project command discovery engine."""

    def __init__(
        self,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        target_os: Optional[str] = None,
        target_shell: Optional[str] = None,
    ) -> None:
        self.max_file_size_bytes = max_file_size_bytes
        self.target_os = target_os or platform.system()
        self.target_shell = target_shell or ("powershell" if self.target_os.lower().startswith("win") else "bash")
        self.preprocessor = TextPreprocessor()
        self.entity_extractor = EntityExtractor()
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._ref_matrix: Any = None
        self._ref_tasks: List[ProjectTask] = []
        self._init_task_matcher()

    def _init_task_matcher(self) -> None:
        """Builds lightweight TF-IDF reference vectors for project task classification."""
        texts: List[str] = []
        tasks: List[ProjectTask] = []
        for task, utterances in _TASK_REFERENCE_UTTERANCES.items():
            for u in utterances:
                texts.append(self.preprocessor.preprocess(u))
                tasks.append(task)

        self._ref_tasks = tasks
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._ref_matrix = self._vectorizer.fit_transform(texts)

    # --------------------------------------------------------------------------
    # Main Recommendation Entry Point
    # --------------------------------------------------------------------------

    def recommend(
        self,
        user_request: str,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
        authorized_project_root: Union[str, Path],
        target_os: Optional[str] = None,
        target_shell: Optional[str] = None,
    ) -> ProjectCommandRecommendation:
        """Generates evidence-backed command recommendations without executing anything."""
        request_clean = (user_request or "").strip()
        eff_os = target_os or self.target_os
        eff_shell = target_shell or (
            "powershell" if eff_os.lower().startswith("win") else ("zsh" if eff_os.lower() in ("darwin", "macos") else "bash")
        )
        if target_os and not target_shell:
            eff_shell = "powershell" if target_os.lower().startswith("win") else ("zsh" if target_os.lower() in ("darwin", "macos") else "bash")

        # 1. Validate authorized_project_root & boundary integrity
        root_valid, resolved_auth_root, boundary_warnings = self._validate_project_boundary(
            authorized_project_root, detection_result, analysis_result
        )
        if not root_valid or resolved_auth_root is None:
            return ProjectCommandRecommendation(
                user_request=request_clean,
                detected_task=ProjectTask.UNKNOWN_PROJECT_TASK,
                project_name=analysis_result.project_name,
                project_root=str(authorized_project_root),
                recommended_commands=[],
                alternative_commands=[],
                explanations=["Project root validation failed; no commands can be recommended."],
                evidence_sources=[],
                confidence=0.0,
                requires_clarification=False,
                risk_level=CommandRiskLevel.LOW,
                execution_allowed=False,
                warnings=boundary_warnings,
            )

        auth_root_str = str(resolved_auth_root)
        warnings: List[str] = list(boundary_warnings)

        # Check for prompt-injection attempts inside README / documentation
        doc_warnings = self._scan_documentation_safety(analysis_result)
        warnings.extend(doc_warnings)

        # 2. Classify the user's natural-language project task
        detected_task, task_conf, task_ambiguous, task_clarification = self._classify_task(request_clean)

        if detected_task == ProjectTask.UNKNOWN_PROJECT_TASK:
            return ProjectCommandRecommendation(
                user_request=request_clean,
                detected_task=ProjectTask.UNKNOWN_PROJECT_TASK,
                project_name=analysis_result.project_name,
                project_root=auth_root_str,
                recommended_commands=[],
                alternative_commands=[],
                explanations=[
                    "Could not map the request to a supported project task. "
                    "Supported tasks include installing dependencies, running the project, "
                    "starting backend/frontend, running tests, building, training ML models, "
                    "listing scripts, checking configuration, or debugging startup."
                ],
                evidence_sources=[],
                confidence=round(task_conf, 3),
                requires_clarification=False,
                risk_level=CommandRiskLevel.LOW,
                execution_allowed=False,
                warnings=warnings,
            )

        # 3. Discover subprojects if monorepo / full-stack layout exists
        subprojects = self._discover_subprojects(resolved_auth_root, detection_result, analysis_result)

        # 4. Generate evidence-backed recommendations for the detected task
        rec_cmds: List[RecommendedCommand] = []
        alt_cmds: List[RecommendedCommand] = []
        explanations: List[str] = []
        requires_clarification = task_ambiguous
        clarification_question = task_clarification

        extracted_entities: Dict[str, Any] = {}
        if detected_task in (ProjectTask.START_BACKEND, ProjectTask.START_FRONTEND):
            rec_cmds, alt_cmds, explanations, req_clar, clar_q = self._handle_service_task(
                detected_task, resolved_auth_root, detection_result, analysis_result, subprojects
            )
            if req_clar:
                requires_clarification = True
                clarification_question = clar_q
        elif detected_task == ProjectTask.RUN_PROJECT:
            rec_cmds, alt_cmds, explanations, req_clar, clar_q = self._handle_run_project(
                resolved_auth_root, detection_result, analysis_result, subprojects
            )
            if req_clar:
                requires_clarification = True
                clarification_question = clar_q
        elif detected_task == ProjectTask.INSTALL_DEPENDENCIES:
            rec_cmds, alt_cmds, explanations = self._handle_install_dependencies(
                resolved_auth_root, detection_result, analysis_result, subprojects
            )
            # Check for ambiguous "Install the package" or specific package install
            lower_req = request_clean.lower()
            if re.search(r"\binstall\s+(the\s+)?package\b", lower_req) and not re.search(r"\bfrom\b|\brequirements\b", lower_req):
                rec_cmds = []
                requires_clarification = True
                clarification_question = "Which package would you like to install?"
                explanations = ["Package name was not specified."]
            else:
                pkg_m = re.search(r"\binstall\s+([a-zA-Z0-9_\-\.]+)\b", lower_req)
                if pkg_m and pkg_m.group(1) not in {"dependencies", "packages", "requirements", "the", "a", "my", "all", "project"}:
                    pkg_name = pkg_m.group(1)
                    extracted_entities["package"] = pkg_name
                    if "Python" in detection_result.detected_languages or not detection_result.detected_languages:
                        rec_cmds = [RecommendedCommand(
                            command=f"python -m pip install {pkg_name}",
                            working_directory=auth_root_str,
                            explanation=f"Installs the Python package '{pkg_name}' using pip.",
                            evidence_source=f"OS/Shell Policy ({eff_os} / {eff_shell})",
                            evidence_category=EvidenceCategory.CONVENTIONAL,
                            confidence=0.90,
                            risk_level=CommandRiskLevel.MEDIUM,
                        )]
                    elif "JavaScript" in detection_result.detected_languages or "TypeScript" in detection_result.detected_languages:
                        pm = self._detect_js_package_manager(resolved_auth_root, detection_result, analysis_result)
                        add_verb = "add" if pm in ("yarn", "pnpm", "bun") else "install"
                        rec_cmds = [RecommendedCommand(
                            command=f"{pm} {add_verb} {pkg_name}",
                            working_directory=auth_root_str,
                            explanation=f"Installs the JavaScript package '{pkg_name}' using {pm}.",
                            evidence_source=f"OS/Shell Policy ({eff_os} / {eff_shell})",
                            evidence_category=EvidenceCategory.CONVENTIONAL,
                            confidence=0.90,
                            risk_level=CommandRiskLevel.MEDIUM,
                        )]
        elif detected_task == ProjectTask.RUN_TESTS:
            rec_cmds, alt_cmds, explanations = self._handle_run_tests(
                resolved_auth_root, detection_result, analysis_result, subprojects
            )
        elif detected_task == ProjectTask.BUILD_PROJECT:
            rec_cmds, alt_cmds, explanations = self._handle_build_project(
                resolved_auth_root, detection_result, analysis_result, subprojects
            )
        elif detected_task == ProjectTask.TRAIN_MODEL:
            rec_cmds, alt_cmds, explanations = self._handle_train_model(
                resolved_auth_root, detection_result, analysis_result
            )
        elif detected_task == ProjectTask.LIST_AVAILABLE_SCRIPTS:
            rec_cmds, alt_cmds, explanations = self._handle_list_scripts(
                resolved_auth_root, analysis_result, subprojects
            )
        elif detected_task == ProjectTask.CHECK_PROJECT_CONFIGURATION:
            rec_cmds, alt_cmds, explanations = self._handle_check_configuration(
                resolved_auth_root, detection_result, analysis_result
            )
        elif detected_task == ProjectTask.DEBUG_STARTUP:
            rec_cmds, alt_cmds, explanations = self._handle_debug_startup(
                resolved_auth_root, detection_result, analysis_result
            )
        elif detected_task == ProjectTask.CREATE_DIRECTORY:
            rec_cmds, alt_cmds, explanations, req_clar, clar_q, extracted_entities = self._handle_create_directory(
                request_clean, resolved_auth_root, eff_os, eff_shell
            )
            if req_clar:
                requires_clarification = True
                clarification_question = clar_q
        elif detected_task == ProjectTask.GENERAL_TERMINAL_COMMAND:
            rec_cmds, alt_cmds, explanations, req_clar, clar_q, extracted_entities = self._handle_general_terminal_command(
                request_clean, resolved_auth_root, eff_os, eff_shell
            )
            if req_clar:
                requires_clarification = True
                clarification_question = clar_q

        # 5. Enforce working-directory boundary validation on every generated command
        rec_cmds = self._filter_safe_commands(rec_cmds, resolved_auth_root, warnings)
        alt_cmds = self._filter_safe_commands(alt_cmds, resolved_auth_root, warnings)

        # Aggregate evidence sources, warnings, and overall risk
        evidence_sources: List[str] = []
        for cmd in rec_cmds + alt_cmds:
            if cmd.evidence_source and cmd.evidence_source not in evidence_sources:
                evidence_sources.append(cmd.evidence_source)
            for w in cmd.warnings:
                if w not in warnings:
                    warnings.append(w)

        overall_risk = self._compute_overall_risk(rec_cmds, alt_cmds)
        overall_conf = self._compute_overall_confidence(task_conf, rec_cmds, alt_cmds, requires_clarification)

        if not rec_cmds and not alt_cmds and not explanations:
            explanations.append(
                f"Insufficient project evidence in '{resolved_auth_root.name}' to recommend a command for {detected_task.value}."
            )

        return ProjectCommandRecommendation(
            user_request=request_clean,
            detected_task=detected_task,
            project_name=analysis_result.project_name,
            project_root=auth_root_str,
            recommended_commands=rec_cmds,
            alternative_commands=alt_cmds,
            explanations=explanations,
            evidence_sources=evidence_sources,
            confidence=round(overall_conf, 3),
            requires_clarification=requires_clarification,
            clarification_question=clarification_question,
            risk_level=overall_risk,
            extracted_entities=extracted_entities,
            target_os=eff_os,
            target_shell=eff_shell,
            execution_allowed=False,
            warnings=warnings,
        )

    # --------------------------------------------------------------------------
    # Security & Boundary Validation
    # --------------------------------------------------------------------------

    def _validate_project_boundary(
        self,
        authorized_project_root: Union[str, Path],
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
    ) -> Tuple[bool, Optional[Path], List[str]]:
        """Validates authorized_project_root and ensures analyzed paths stay inside it."""
        warnings: List[str] = []
        raw_str = str(authorized_project_root)

        if ".." in Path(raw_str).parts:
            warnings.append(f"Security: Path traversal ('..') rejected in authorized_project_root: {raw_str}")
            return False, None, warnings

        try:
            auth_path = Path(raw_str)
            if not auth_path.exists() or not auth_path.is_dir():
                warnings.append(f"Invalid authorized_project_root: directory does not exist ({raw_str})")
                return False, None, warnings
            resolved_auth = auth_path.resolve()
        except Exception as e:
            warnings.append(f"Failed to resolve authorized_project_root: {e}")
            return False, None, warnings

        # Verify analysis_result.project_root is inside or equal to resolved_auth
        try:
            if ".." in Path(analysis_result.project_root).parts:
                warnings.append("Security: Path traversal detected in analysis_result.project_root.")
                return False, None, warnings
            resolved_analysis = Path(analysis_result.project_root).resolve()
            if resolved_analysis != resolved_auth and resolved_auth not in resolved_analysis.parents:
                warnings.append(
                    f"Security: Analyzed project root '{resolved_analysis}' is outside authorized root '{resolved_auth}'."
                )
                return False, None, warnings
        except Exception as e:
            warnings.append(f"Security: Could not verify analysis project_root boundary: {e}")
            return False, None, warnings

        return True, resolved_auth, warnings

    def _validate_working_directory(self, candidate: Path, authorized_root: Path) -> bool:
        """Ensures a recommended working directory never escapes authorized_root."""
        try:
            if ".." in candidate.parts:
                return False
            resolved = candidate.resolve()
            return resolved == authorized_root or authorized_root in resolved.parents
        except Exception:
            return False

    def _filter_safe_commands(
        self,
        commands: List[RecommendedCommand],
        authorized_root: Path,
        warnings: List[str],
    ) -> List[RecommendedCommand]:
        """Filters out any command whose working directory escapes authorized_root."""
        safe: List[RecommendedCommand] = []
        for cmd in commands:
            wd_path = Path(cmd.working_directory)
            if not self._validate_working_directory(wd_path, authorized_root):
                warnings.append(
                    f"Security: Rejected command '{cmd.command}' with external working directory '{cmd.working_directory}'."
                )
                continue
            safe.append(cmd)
        return safe

    def _scan_documentation_safety(self, analysis_result: ProjectAnalysisResult) -> List[str]:
        """Detects prompt-injection or dangerous commands embedded in untrusted README fields."""
        warnings: List[str] = []
        doc_texts = [
            analysis_result.project_description or "",
            analysis_result.documented_installation_instructions or "",
            analysis_result.documented_run_instructions or "",
            analysis_result.documented_test_instructions or "",
        ]
        combined = "\n".join(doc_texts)
        for pat in _PROMPT_INJECTION_PATTERNS:
            if pat.search(combined):
                warnings.append(
                    "Security: Untrusted project documentation contains prompt-injection-like text; "
                    "safety policy and execution restrictions remain strictly enforced."
                )
                break
        for pat in _DANGEROUS_DOC_COMMAND_PATTERNS:
            if pat.search(combined):
                warnings.append(
                    "Security: Untrusted documentation contains potentially destructive shell patterns; "
                    "those commands were excluded from recommendations."
                )
                break
        return warnings

    def _is_safe_documented_command(self, cmd_text: str) -> bool:
        """Checks whether an extracted README command is free of prompt-injection / destructive patterns."""
        for pat in _PROMPT_INJECTION_PATTERNS + _DANGEROUS_DOC_COMMAND_PATTERNS:
            if pat.search(cmd_text):
                return False
        return True

    # --------------------------------------------------------------------------
    # NLP Task Classification (Reuses TextPreprocessor + TF-IDF Cosine Similarity)
    # --------------------------------------------------------------------------

    def _classify_task(self, user_request: str) -> Tuple[ProjectTask, float, bool, Optional[str]]:
        """Classifies the natural-language request into a ProjectTask."""
        if not user_request:
            return ProjectTask.UNKNOWN_PROJECT_TASK, 0.0, False, None

        lower = user_request.lower()

        # Check explicit competing-task ambiguity (e.g., "should I build or run this?")
        has_build_kw = bool(re.search(r"\b(build|compile|bundle)\b", lower))
        has_run_kw = bool(re.search(r"\b(run|start|launch)\b", lower))
        has_test_kw = bool(re.search(r"\b(test|tests|pytest|jest|unittest)\b", lower))
        if (" or " in lower) and sum([has_build_kw, has_run_kw, has_test_kw]) >= 2:
            return (
                ProjectTask.RUN_PROJECT if has_run_kw else ProjectTask.BUILD_PROJECT,
                0.5,
                True,
                "Your request mentions multiple actions. Would you like to run, build, or test the project?",
            )

        # Compute TF-IDF semantic similarity
        preprocessed = self.preprocessor.preprocess(user_request)
        task_scores: Dict[ProjectTask, float] = {t: 0.0 for t in ProjectTask if t != ProjectTask.UNKNOWN_PROJECT_TASK}

        if self._vectorizer is not None and self._ref_matrix is not None and preprocessed.strip():
            q_vec = self._vectorizer.transform([preprocessed])
            sims = cosine_similarity(q_vec, self._ref_matrix).flatten()
            for idx, score in enumerate(sims):
                t = self._ref_tasks[idx]
                if score > task_scores[t]:
                    task_scores[t] = float(score)

        # Add deterministic keyword/phrase boosts for precision on short or domain-specific queries
        boosts: Dict[ProjectTask, float] = {
            ProjectTask.INSTALL_DEPENDENCIES: 0.0,
            ProjectTask.RUN_PROJECT: 0.0,
            ProjectTask.START_BACKEND: 0.0,
            ProjectTask.START_FRONTEND: 0.0,
            ProjectTask.RUN_TESTS: 0.0,
            ProjectTask.BUILD_PROJECT: 0.0,
            ProjectTask.TRAIN_MODEL: 0.0,
            ProjectTask.LIST_AVAILABLE_SCRIPTS: 0.0,
            ProjectTask.CHECK_PROJECT_CONFIGURATION: 0.0,
            ProjectTask.DEBUG_STARTUP: 0.0,
            ProjectTask.CREATE_DIRECTORY: 0.0,
            ProjectTask.GENERAL_TERMINAL_COMMAND: 0.0,
        }

        if re.search(r"\b(install|dependencies|packages|requirements|setup)\b", lower):
            boosts[ProjectTask.INSTALL_DEPENDENCIES] += 0.55
        if re.search(r"\b(backend|api|server)\b", lower) and re.search(r"\b(start|run|launch|boot)\b", lower):
            boosts[ProjectTask.START_BACKEND] += 0.65
        if re.search(r"\b(frontend|ui|client|web\s*app)\b", lower) and re.search(r"\b(start|run|launch|serve)\b", lower):
            boosts[ProjectTask.START_FRONTEND] += 0.65
        if re.search(r"\b(run|start|launch|execute)\b", lower) and re.search(r"\b(project|app|application|this)\b", lower):
            boosts[ProjectTask.RUN_PROJECT] += 0.50
        if re.search(r"\b(test|tests|testing|pytest|jest|unittest|spec)\b", lower):
            boosts[ProjectTask.RUN_TESTS] += 0.60
        if re.search(r"\b(build|compile|bundle|package|docker\s+build)\b", lower):
            boosts[ProjectTask.BUILD_PROJECT] += 0.60
        if re.search(r"\b(train|training|fit|fine-?tune|epoch)\b", lower):
            boosts[ProjectTask.TRAIN_MODEL] += 0.65
        if re.search(r"\b(list|show|what|available|declared)\b", lower) and re.search(r"\b(scripts?|commands?)\b", lower):
            boosts[ProjectTask.LIST_AVAILABLE_SCRIPTS] += 0.65
        if re.search(r"\b(config|configuration|stack|frameworks?|dependencies|info|summary|inspect)\b", lower) and not re.search(r"\binstall\b", lower):
            boosts[ProjectTask.CHECK_PROJECT_CONFIGURATION] += 0.55
        if re.search(r"\b(debug|troubleshoot|diagnose|why\s+won'?t|fail(s|ing)?\s+to\s+start|startup\s+error|crash)\b", lower):
            boosts[ProjectTask.DEBUG_STARTUP] += 0.65

        # Directory creation intent
        if re.search(r"\b(create|make|new|mkdir)\b", lower) and re.search(r"\b(folder|folders|directory|directories|dir)\b", lower):
            boosts[ProjectTask.CREATE_DIRECTORY] += 0.85

        # General-purpose terminal command signals
        if re.search(r"\bversion\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.75
        if re.search(r"\b(git|commits?|uncommitted|branch)\b", lower) and not re.search(r"\brun\s+tests\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.80
        if re.search(r"\b(list|show|find|search|locate)\b", lower) and re.search(
            r"\b(files?|folders?|directories|directory|hidden|python|installed)\b|\.[a-z0-9]{1,5}\b", lower
        ) and not re.search(r"\b(scripts?|project\s+config|configuration)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.78
        if re.search(r"\b(where\s+am\s+i|current\s+(directory|folder|path|dir)|working\s+(directory|folder|path)|present\s+working\s+directory|pwd)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.85
        if re.search(r"\b(move\s+into|go\s+one\s+directory\s+up|cd\s+|change\s+directory|navigate\s+to|parent\s+directory)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.82
        if re.search(r"\b(empty\s+file|create\s+(a\s+)?file|make\s+(an?\s+)?(empty\s+)?file|touch|copy|rename|move\s+this|delete|remove)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.80
        if re.search(r"\b(contents?\s+of|read\s+|view\s+|first\s+\d+\s+lines|last\s+\d+\s+lines|head|tail)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.80
        if re.search(r"\b(search\s+for|grep|where\s+\w+\s+is\s+installed)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.82
        if re.search(r"\b(permissions?|executable|chmod|ownership|acl)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.80
        if re.search(r"\b(running\s+processes?|processes|system\s+info|system\s+information|environment\s+variables?|disk\s+space|free\s+space|storage\s+space|available\s+disk|drive\s+space)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.80
        if re.search(r"\b(port|listening\s+on\s+port|ip\s+address|reachable|ping)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.82
        if re.search(r"\b(compress|zip|extract|unzip|archive|tar)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.82
        if re.search(r"\b(count\s+lines|sort\s+lines|word\s+count)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.82
        if re.search(r"\b(clear\s+(the\s+)?terminal|clear\s+screen|command\s+history)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.82
        if re.search(r"\b(virtual\s+environment|venv|installed\s+python\s+packages|pip\s+list)\b", lower):
            boosts[ProjectTask.GENERAL_TERMINAL_COMMAND] += 0.82

        combined_scores: List[Tuple[ProjectTask, float]] = []
        for task, sem_score in task_scores.items():
            total = min(1.0, sem_score * 0.6 + boosts.get(task, 0.0))
            combined_scores.append((task, total))

        combined_scores.sort(key=lambda x: x[1], reverse=True)
        top_task, top_score = combined_scores[0]

        if top_score < 0.25 or (boosts.get(top_task, 0.0) == 0.0 and task_scores.get(top_task, 0.0) < 0.45):
            return ProjectTask.UNKNOWN_PROJECT_TASK, top_score, False, None

        return top_task, top_score, False, None

    # --------------------------------------------------------------------------
    # Monorepo / Subproject Discovery (Strictly Read-Only & Bounded)
    # --------------------------------------------------------------------------

    def _discover_subprojects(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
    ) -> List[SubprojectInfo]:
        """Discovers bounded subprojects (backend/, frontend/, apps/*, services/*)."""
        subprojects: List[SubprojectInfo] = []
        candidate_dirs: List[Path] = []

        try:
            for entry in sorted(os.scandir(root), key=lambda e: e.name.lower()):
                if not entry.is_dir(follow_symlinks=False):
                    continue
                if entry.name in IGNORED_DIRS or entry.name.startswith("."):
                    continue
                sub_path = Path(entry.path)
                if not self._validate_working_directory(sub_path, root):
                    continue
                candidate_dirs.append(sub_path)

                # Depth 2 for apps/, services/, packages/
                if entry.name.lower() in {"apps", "services", "packages"}:
                    try:
                        for sub_entry in sorted(os.scandir(sub_path), key=lambda e: e.name.lower()):
                            if sub_entry.is_dir(follow_symlinks=False) and sub_entry.name not in IGNORED_DIRS:
                                nested_path = Path(sub_entry.path)
                                if self._validate_working_directory(nested_path, root):
                                    candidate_dirs.append(nested_path)
                    except OSError:
                        pass
        except OSError:
            return subprojects

        for cdir in candidate_dirs:
            info = self._inspect_subproject_dir(cdir, root)
            if info is not None:
                subprojects.append(info)

        return subprojects

    def _inspect_subproject_dir(self, cdir: Path, root: Path) -> Optional[SubprojectInfo]:
        """Inspects a candidate subproject directory for manifests without modifying anything."""
        manifests: List[str] = []
        languages: List[str] = []
        scripts: Dict[str, str] = {}
        deps: List[str] = []
        entry_points: List[str] = []
        pm: Optional[str] = None

        pkg_json = cdir / "package.json"
        req_txt = cdir / "requirements.txt"
        pyproject = cdir / "pyproject.toml"
        pom_xml = cdir / "pom.xml"

        if pkg_json.is_file() and pkg_json.stat().st_size <= self.max_file_size_bytes:
            manifests.append("package.json")
            languages.append("JavaScript")
            try:
                data = json.loads(pkg_json.read_text(encoding="utf-8", errors="replace"))
                if isinstance(data, dict):
                    if isinstance(data.get("scripts"), dict):
                        scripts = {str(k): str(v) for k, v in data["scripts"].items()}
                    if isinstance(data.get("dependencies"), dict):
                        deps.extend(data["dependencies"].keys())
                    if "main" in data:
                        entry_points.append(str(data["main"]))
            except Exception:
                pass
            if (cdir / "pnpm-lock.yaml").is_file():
                pm = "pnpm"
            elif (cdir / "yarn.lock").is_file():
                pm = "yarn"
            elif (cdir / "bun.lockb").is_file() or (cdir / "bun.lock").is_file():
                pm = "bun"
            else:
                pm = "npm"

        if req_txt.is_file() and req_txt.stat().st_size <= self.max_file_size_bytes:
            manifests.append("requirements.txt")
            if "Python" not in languages:
                languages.append("Python")
            try:
                for line in req_txt.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        pkg_name = re.split(r"[=<>!~;\s]", line)[0].strip()
                        if pkg_name:
                            deps.append(pkg_name)
            except Exception:
                pass

        if pyproject.is_file():
            manifests.append("pyproject.toml")
            if "Python" not in languages:
                languages.append("Python")

        if pom_xml.is_file():
            manifests.append("pom.xml")
            languages.append("Java")

        for ep in ("main.py", "app.py", "server.py", "manage.py", "index.js", "index.ts", "server.js", "server.ts"):
            if (cdir / ep).is_file():
                entry_points.append(ep)

        if not manifests and not entry_points:
            return None

        rel = str(cdir.relative_to(root)).replace("\\", "/")
        name_lower = cdir.name.lower()
        deps_lower = {d.lower() for d in deps}

        # Determine role
        if any(k in name_lower for k in ("backend", "api", "server")) or (
            "Python" in languages and any(k in deps_lower for k in ("fastapi", "flask", "django", "uvicorn"))
        ) or ("express" in deps_lower or "nestjs" in deps_lower):
            role = "backend"
        elif any(k in name_lower for k in ("frontend", "web", "client", "ui")) or any(
            k in deps_lower for k in ("react", "vue", "next", "vite", "@angular/core", "svelte")
        ):
            role = "frontend"
        else:
            role = "service"

        return SubprojectInfo(
            name=cdir.name,
            relative_path=rel,
            working_directory=str(cdir.resolve()),
            role=role,
            languages=languages,
            package_manager=pm,
            scripts=scripts,
            manifests=manifests,
            entry_points=entry_points,
            dependencies=deps,
        )

    # --------------------------------------------------------------------------
    # Ecosystem-Specific Task Handlers
    # --------------------------------------------------------------------------

    def _detect_js_package_manager(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
    ) -> str:
        """Determines the JS package manager from lockfiles/markers/build_config."""
        pms = set(detection_result.package_managers)
        markers = set(detection_result.project_markers)
        declared = str(analysis_result.build_configuration.get("declared_package_manager", "")).lower()

        if "pnpm" in pms or "pnpm-lock.yaml" in markers or declared.startswith("pnpm") or (root / "pnpm-lock.yaml").is_file():
            return "pnpm"
        if "yarn" in pms or "yarn.lock" in markers or declared.startswith("yarn") or (root / "yarn.lock").is_file():
            return "yarn"
        if "bun" in pms or "bun.lockb" in markers or "bun.lock" in markers or declared.startswith("bun") or (root / "bun.lockb").is_file():
            return "bun"
        return "npm"

    def _js_script_command(self, pm: str, script_name: str) -> str:
        if pm == "yarn":
            return f"yarn {script_name}"
        if pm == "pnpm":
            return f"pnpm run {script_name}"
        if pm == "bun":
            return f"bun run {script_name}"
        return f"npm run {script_name}"

    def _script_risk_level(self, script_name: str, script_body: str = "") -> CommandRiskLevel:
        combined = f"{script_name} {script_body}".lower()
        if any(re.search(rf"\b{kw}\b", combined) for kw in _HIGH_RISK_SCRIPT_KEYWORDS):
            return CommandRiskLevel.HIGH
        return CommandRiskLevel.MEDIUM

    def _has_wrapper(self, root: Path, detection_result: ProjectDetectionResult, names: Tuple[str, ...]) -> Optional[str]:
        markers = set(detection_result.project_markers)
        for name in names:
            if name in markers or (root / name).is_file():
                return name
        return None

    def _handle_install_dependencies(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
        subprojects: List[SubprojectInfo],
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str]]:
        rec: List[RecommendedCommand] = []
        alt: List[RecommendedCommand] = []
        explanations: List[str] = []

        files = set(analysis_result.files_analyzed)
        markers = set(detection_result.project_markers)
        pms = set(detection_result.package_managers)
        root_str = str(root)

        # Python
        if "requirements.txt" in files or "requirements.txt" in markers:
            rec.append(RecommendedCommand(
                command="python -m pip install -r requirements.txt",
                working_directory=root_str,
                explanation="Installs Python dependencies declared in requirements.txt.",
                evidence_source="requirements.txt",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.95,
                risk_level=CommandRiskLevel.MEDIUM,
            ))
        elif "Pipfile" in files or "Pipfile" in markers or "pipenv" in pms:
            rec.append(RecommendedCommand(
                command="pipenv install",
                working_directory=root_str,
                explanation="Installs Python dependencies from Pipfile using Pipenv.",
                evidence_source="Pipfile",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
            ))
        elif "pyproject.toml" in files or "pyproject.toml" in markers:
            if "poetry" in pms or "poetry" in detection_result.build_tools:
                rec.append(RecommendedCommand(
                    command="poetry install",
                    working_directory=root_str,
                    explanation="Installs Python dependencies managed by Poetry in pyproject.toml.",
                    evidence_source="pyproject.toml",
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=0.92,
                    risk_level=CommandRiskLevel.MEDIUM,
                ))
            else:
                rec.append(RecommendedCommand(
                    command="python -m pip install -e .",
                    working_directory=root_str,
                    explanation="Installs the Python package and dependencies declared in pyproject.toml.",
                    evidence_source="pyproject.toml",
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=0.85,
                    risk_level=CommandRiskLevel.MEDIUM,
                ))

        # JavaScript / TypeScript at root
        if "package.json" in files or "package.json" in markers:
            pm = self._detect_js_package_manager(root, detection_result, analysis_result)
            rec.append(RecommendedCommand(
                command=f"{pm} install",
                working_directory=root_str,
                explanation=f"Installs JavaScript/TypeScript dependencies from package.json using {pm}.",
                evidence_source="package.json",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.95,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # Flutter / Dart
        if "pubspec.yaml" in files or "pubspec.yaml" in markers:
            is_flutter = bool(analysis_result.build_configuration.get("flutter_project")) or "Flutter" in detection_result.frameworks
            cmd_txt = "flutter pub get" if is_flutter else "dart pub get"
            rec.append(RecommendedCommand(
                command=cmd_txt,
                working_directory=root_str,
                explanation="Fetches Dart/Flutter packages declared in pubspec.yaml.",
                evidence_source="pubspec.yaml",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.93,
                risk_level=CommandRiskLevel.MEDIUM,
            ))

        # .NET
        dotnet_files = [f for f in files.union(markers) if f.endswith((".csproj", ".fsproj", ".sln"))]
        if dotnet_files:
            rec.append(RecommendedCommand(
                command="dotnet restore",
                working_directory=root_str,
                explanation="Restores NuGet dependencies for the .NET project.",
                evidence_source=dotnet_files[0],
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
            ))

        # Subprojects
        for sp in subprojects:
            if "requirements.txt" in sp.manifests:
                rec.append(RecommendedCommand(
                    command="python -m pip install -r requirements.txt",
                    working_directory=sp.working_directory,
                    explanation=f"Installs Python dependencies for subproject '{sp.relative_path}'.",
                    evidence_source=f"{sp.relative_path}/requirements.txt",
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=0.90,
                    risk_level=CommandRiskLevel.MEDIUM,
                ))
            if "package.json" in sp.manifests:
                pm = sp.package_manager or "npm"
                rec.append(RecommendedCommand(
                    command=f"{pm} install",
                    working_directory=sp.working_directory,
                    explanation=f"Installs {pm} dependencies for subproject '{sp.relative_path}'.",
                    evidence_source=f"{sp.relative_path}/package.json",
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=0.90,
                    risk_level=CommandRiskLevel.MEDIUM,
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        # Documented installation fallback
        if analysis_result.documented_installation_instructions:
            doc_cmds = self._extract_commands_from_doc(analysis_result.documented_installation_instructions)
            for dc in doc_cmds:
                if not any(c.command == dc for c in rec):
                    alt.append(RecommendedCommand(
                        command=dc,
                        working_directory=root_str,
                        explanation="Installation command documented in project README.",
                        evidence_source="README",
                        evidence_category=EvidenceCategory.DOCUMENTED,
                        confidence=0.80,
                        risk_level=CommandRiskLevel.MEDIUM,
                        warnings=[_ARBITRARY_CODE_WARNING],
                    ))

        if rec:
            explanations.append(f"Found {len(rec)} dependency installation command(s) backed by project manifests.")
        else:
            explanations.append("No recognized dependency manifest was found to recommend an install command.")

        return rec, alt, explanations

    def _handle_run_project(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
        subprojects: List[SubprojectInfo],
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str], bool, Optional[str]]:
        rec: List[RecommendedCommand] = []
        alt: List[RecommendedCommand] = []
        explanations: List[str] = []

        # Check full-stack / multi-service ambiguity
        backends = [sp for sp in subprojects if sp.role == "backend"]
        frontends = [sp for sp in subprojects if sp.role == "frontend"]
        if backends and frontends and not analysis_result.available_scripts:
            for sp in backends + frontends:
                alt.extend(self._build_subproject_run_commands(sp))
            explanations.append(
                "Detected both backend and frontend subprojects. Clarification is needed to choose which service to run."
            )
            return (
                [],
                alt,
                explanations,
                True,
                f"This project has both backend ({backends[0].relative_path}) and frontend ({frontends[0].relative_path}) services. Which one would you like to run?",
            )

        root_str = str(root)
        scripts = analysis_result.available_scripts
        files = set(analysis_result.files_analyzed)
        markers = set(detection_result.project_markers)

        # 1. JavaScript / TypeScript declared scripts ONLY
        if "package.json" in files or "package.json" in markers:
            pm = self._detect_js_package_manager(root, detection_result, analysis_result)
            for s_name in ("dev", "start", "serve"):
                if s_name in scripts:
                    cmd_str = self._js_script_command(pm, s_name)
                    rec.append(RecommendedCommand(
                        command=cmd_str,
                        working_directory=root_str,
                        explanation=f"Runs the '{s_name}' script declared in package.json ('{scripts[s_name]}').",
                        evidence_source="package.json",
                        evidence_category=EvidenceCategory.PROJECT_DEFINED,
                        confidence=0.95,
                        risk_level=self._script_risk_level(s_name, scripts[s_name]),
                        warnings=[_ARBITRARY_CODE_WARNING],
                    ))
                    break

        # 2. Python entry points
        if "Python" in detection_result.detected_languages:
            deps_lower = {d.lower() for d in analysis_result.dependencies}
            eps = analysis_result.entry_points
            if "manage.py" in eps and ("django" in deps_lower or "Django" in detection_result.frameworks):
                rec.append(RecommendedCommand(
                    command="python manage.py runserver",
                    working_directory=root_str,
                    explanation="Starts the Django development server using manage.py.",
                    evidence_source="manage.py",
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=0.90,
                    risk_level=CommandRiskLevel.MEDIUM,
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))
            else:
                for ep in ("main.py", "app.py", "server.py", "run.py"):
                    if ep in eps:
                        rec.append(RecommendedCommand(
                            command=f"python {ep}",
                            working_directory=root_str,
                            explanation=f"Executes the detected Python entry point '{ep}'.",
                            evidence_source=ep,
                            evidence_category=EvidenceCategory.CONVENTIONAL,
                            confidence=0.88,
                            risk_level=CommandRiskLevel.MEDIUM,
                            warnings=[_ARBITRARY_CODE_WARNING],
                        ))
                        break

        # 3. Java (Maven / Gradle)
        if "Maven" in detection_result.build_tools or "pom.xml" in files:
            wrapper = self._has_wrapper(root, detection_result, ("mvnw.cmd", "mvnw"))
            mvn_bin = f".\\{wrapper}" if wrapper else "mvn"
            if "Spring Boot" in detection_result.frameworks:
                rec.append(RecommendedCommand(
                    command=f"{mvn_bin} spring-boot:run",
                    working_directory=root_str,
                    explanation="Runs the Spring Boot application via Maven.",
                    evidence_source="pom.xml",
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=0.90,
                    risk_level=CommandRiskLevel.MEDIUM,
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))
        if "Gradle" in detection_result.build_tools or any(f in files for f in ("build.gradle", "build.gradle.kts")):
            wrapper = self._has_wrapper(root, detection_result, ("gradlew.bat", "gradlew"))
            gr_bin = f".\\{wrapper}" if wrapper else "gradle"
            task = "bootRun" if "Spring Boot" in detection_result.frameworks else "run"
            rec.append(RecommendedCommand(
                command=f"{gr_bin} {task}",
                working_directory=root_str,
                explanation=f"Runs the Gradle '{task}' task.",
                evidence_source="build.gradle",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.85,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # 4. Flutter / Dart
        if "pubspec.yaml" in files or "pubspec.yaml" in markers:
            is_flutter = bool(analysis_result.build_configuration.get("flutter_project")) or "Flutter" in detection_result.frameworks
            rec.append(RecommendedCommand(
                command="flutter run" if is_flutter else "dart run",
                working_directory=root_str,
                explanation="Launches the Flutter/Dart application.",
                evidence_source="pubspec.yaml",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.90,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # 5. .NET
        dotnet_files = [f for f in files.union(markers) if f.endswith((".csproj", ".fsproj"))]
        if dotnet_files:
            rec.append(RecommendedCommand(
                command="dotnet run",
                working_directory=root_str,
                explanation=f"Runs the .NET project defined in {dotnet_files[0]}.",
                evidence_source=dotnet_files[0],
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.90,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # 6. Docker Compose
        if analysis_result.infrastructure_configuration.get("docker_compose_services"):
            alt.append(RecommendedCommand(
                command="docker compose up",
                working_directory=root_str,
                explanation="Starts the services defined in Docker Compose configuration.",
                evidence_source="docker-compose",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.85,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=["Requires Docker Engine to be installed and running."],
            ))

        # 7. Documented run instructions
        if analysis_result.documented_run_instructions:
            for dc in self._extract_commands_from_doc(analysis_result.documented_run_instructions):
                if not any(c.command == dc for c in rec):
                    target_list = rec if not rec else alt
                    target_list.append(RecommendedCommand(
                        command=dc,
                        working_directory=root_str,
                        explanation="Run command extracted from project README.",
                        evidence_source="README",
                        evidence_category=EvidenceCategory.DOCUMENTED,
                        confidence=0.82,
                        risk_level=CommandRiskLevel.MEDIUM,
                        warnings=[_ARBITRARY_CODE_WARNING],
                    ))

        if rec:
            explanations.append("Recommended project run command(s) based on detected manifests and entry points.")
        else:
            explanations.append(
                "No runnable entry point or declared start/dev script was found in the project manifests."
            )

        return rec, alt, explanations, False, None

    def _build_subproject_run_commands(self, sp: SubprojectInfo) -> List[RecommendedCommand]:
        cmds: List[RecommendedCommand] = []
        if "package.json" in sp.manifests:
            pm = sp.package_manager or "npm"
            for s_name in ("dev", "start", "serve"):
                if s_name in sp.scripts:
                    cmds.append(RecommendedCommand(
                        command=self._js_script_command(pm, s_name),
                        working_directory=sp.working_directory,
                        explanation=f"Starts '{sp.relative_path}' using declared script '{s_name}'.",
                        evidence_source=f"{sp.relative_path}/package.json",
                        evidence_category=EvidenceCategory.PROJECT_DEFINED,
                        confidence=0.92,
                        risk_level=self._script_risk_level(s_name, sp.scripts[s_name]),
                        warnings=[_ARBITRARY_CODE_WARNING],
                    ))
                    break
        if "Python" in sp.languages:
            for ep in ("main.py", "app.py", "server.py", "manage.py"):
                if ep in sp.entry_points:
                    cmd_str = "python manage.py runserver" if ep == "manage.py" else f"python {ep}"
                    cmds.append(RecommendedCommand(
                        command=cmd_str,
                        working_directory=sp.working_directory,
                        explanation=f"Starts Python service '{sp.relative_path}' via '{ep}'.",
                        evidence_source=f"{sp.relative_path}/{ep}",
                        evidence_category=EvidenceCategory.CONVENTIONAL,
                        confidence=0.88,
                        risk_level=CommandRiskLevel.MEDIUM,
                        warnings=[_ARBITRARY_CODE_WARNING],
                    ))
                    break
        return cmds

    def _handle_service_task(
        self,
        task: ProjectTask,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
        subprojects: List[SubprojectInfo],
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str], bool, Optional[str]]:
        target_role = "backend" if task == ProjectTask.START_BACKEND else "frontend"
        matching = [sp for sp in subprojects if sp.role == target_role]

        rec: List[RecommendedCommand] = []
        alt: List[RecommendedCommand] = []
        explanations: List[str] = []

        if matching:
            for sp in matching:
                rec.extend(self._build_subproject_run_commands(sp))
            if rec:
                explanations.append(f"Targeted {target_role} subproject(s): {', '.join(sp.relative_path for sp in matching)}.")
                return rec, alt, explanations, False, None

        # Fallback to root if single-repo matches role
        if target_role == "backend" and (
            "Python" in detection_result.detected_languages
            or any(fw in detection_result.frameworks for fw in ("Express", "NestJS", "FastAPI", "Flask", "Django", "Spring Boot"))
        ):
            return self._handle_run_project(root, detection_result, analysis_result, [])
        if target_role == "frontend" and any(
            fw in detection_result.frameworks for fw in ("React", "Vue", "Next.js", "Angular", "Svelte", "Vite")
        ):
            return self._handle_run_project(root, detection_result, analysis_result, [])

        explanations.append(f"No {target_role} service or manifest was detected in this project.")
        return [], [], explanations, False, None

    def _handle_run_tests(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
        subprojects: List[SubprojectInfo],
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str]]:
        rec: List[RecommendedCommand] = []
        alt: List[RecommendedCommand] = []
        explanations: List[str] = []
        root_str = str(root)

        files = set(analysis_result.files_analyzed)
        markers = set(detection_result.project_markers)
        scripts = analysis_result.available_scripts
        all_deps = {d.lower() for d in analysis_result.dependencies + analysis_result.development_dependencies}
        test_dirs = analysis_result.project_structure.get("test_dirs", [])

        # Python testing (do not assume pytest if no pytest evidence)
        if "Python" in detection_result.detected_languages:
            has_pytest = (
                "pytest" in all_deps
                or analysis_result.test_configuration.get("framework") == "pytest"
                or (root / "pytest.ini").is_file()
            )
            if has_pytest:
                rec.append(RecommendedCommand(
                    command="python -m pytest",
                    working_directory=root_str,
                    explanation="Runs the Python test suite using pytest.",
                    evidence_source="pytest dependency/config",
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=0.92,
                    risk_level=CommandRiskLevel.MEDIUM,
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))
            elif test_dirs:
                rec.append(RecommendedCommand(
                    command="python -m unittest discover",
                    working_directory=root_str,
                    explanation="Runs Python tests using standard-library unittest discovery (no pytest configuration found).",
                    evidence_source=f"test directory ({test_dirs[0]})",
                    evidence_category=EvidenceCategory.INFERRED,
                    confidence=0.72,
                    risk_level=CommandRiskLevel.MEDIUM,
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        # JS/TS declared test script ONLY
        if "package.json" in files or "package.json" in markers:
            if "test" in scripts:
                pm = self._detect_js_package_manager(root, detection_result, analysis_result)
                rec.append(RecommendedCommand(
                    command=self._js_script_command(pm, "test"),
                    working_directory=root_str,
                    explanation=f"Runs the 'test' script declared in package.json ('{scripts['test']}').",
                    evidence_source="package.json",
                    evidence_category=EvidenceCategory.PROJECT_DEFINED,
                    confidence=0.95,
                    risk_level=self._script_risk_level("test", scripts["test"]),
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        # Java
        if "Maven" in detection_result.build_tools or "pom.xml" in files:
            wrapper = self._has_wrapper(root, detection_result, ("mvnw.cmd", "mvnw"))
            mvn_bin = f".\\{wrapper}" if wrapper else "mvn"
            rec.append(RecommendedCommand(
                command=f"{mvn_bin} test",
                working_directory=root_str,
                explanation="Executes Maven unit tests.",
                evidence_source="pom.xml",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))
        if "Gradle" in detection_result.build_tools or any(f in files for f in ("build.gradle", "build.gradle.kts")):
            wrapper = self._has_wrapper(root, detection_result, ("gradlew.bat", "gradlew"))
            gr_bin = f".\\{wrapper}" if wrapper else "gradle"
            rec.append(RecommendedCommand(
                command=f"{gr_bin} test",
                working_directory=root_str,
                explanation="Executes Gradle test suite.",
                evidence_source="build.gradle",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # Flutter / Dart
        if "pubspec.yaml" in files or "pubspec.yaml" in markers:
            is_flutter = bool(analysis_result.build_configuration.get("flutter_project")) or "Flutter" in detection_result.frameworks
            rec.append(RecommendedCommand(
                command="flutter test" if is_flutter else "dart test",
                working_directory=root_str,
                explanation="Runs Dart/Flutter tests.",
                evidence_source="pubspec.yaml",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # .NET
        dotnet_files = [f for f in files.union(markers) if f.endswith((".csproj", ".fsproj", ".sln"))]
        if dotnet_files:
            rec.append(RecommendedCommand(
                command="dotnet test",
                working_directory=root_str,
                explanation="Runs .NET tests.",
                evidence_source=dotnet_files[0],
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # Subproject test scripts
        for sp in subprojects:
            if "test" in sp.scripts:
                pm = sp.package_manager or "npm"
                rec.append(RecommendedCommand(
                    command=self._js_script_command(pm, "test"),
                    working_directory=sp.working_directory,
                    explanation=f"Runs declared 'test' script in '{sp.relative_path}'.",
                    evidence_source=f"{sp.relative_path}/package.json",
                    evidence_category=EvidenceCategory.PROJECT_DEFINED,
                    confidence=0.90,
                    risk_level=self._script_risk_level("test", sp.scripts["test"]),
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        # Documented test commands
        if analysis_result.documented_test_instructions:
            for dc in self._extract_commands_from_doc(analysis_result.documented_test_instructions):
                if not any(c.command == dc for c in rec):
                    target = rec if not rec else alt
                    target.append(RecommendedCommand(
                        command=dc,
                        working_directory=root_str,
                        explanation="Test command documented in README.",
                        evidence_source="README",
                        evidence_category=EvidenceCategory.DOCUMENTED,
                        confidence=0.82,
                        risk_level=CommandRiskLevel.MEDIUM,
                        warnings=[_ARBITRARY_CODE_WARNING],
                    ))

        if rec:
            explanations.append(f"Identified {len(rec)} test command(s) from project configuration.")
        else:
            explanations.append("No test framework, test script, or test directory was detected.")

        return rec, alt, explanations

    def _handle_build_project(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
        subprojects: List[SubprojectInfo],
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str]]:
        rec: List[RecommendedCommand] = []
        alt: List[RecommendedCommand] = []
        explanations: List[str] = []
        root_str = str(root)

        files = set(analysis_result.files_analyzed)
        markers = set(detection_result.project_markers)
        scripts = analysis_result.available_scripts
        build_cfg = analysis_result.build_configuration

        # JS/TS declared build script ONLY
        if ("package.json" in files or "package.json" in markers) and "build" in scripts:
            pm = self._detect_js_package_manager(root, detection_result, analysis_result)
            rec.append(RecommendedCommand(
                command=self._js_script_command(pm, "build"),
                working_directory=root_str,
                explanation=f"Runs the 'build' script declared in package.json ('{scripts['build']}').",
                evidence_source="package.json",
                evidence_category=EvidenceCategory.PROJECT_DEFINED,
                confidence=0.95,
                risk_level=self._script_risk_level("build", scripts["build"]),
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # Java Maven / Gradle
        if "Maven" in detection_result.build_tools or "pom.xml" in files:
            wrapper = self._has_wrapper(root, detection_result, ("mvnw.cmd", "mvnw"))
            mvn_bin = f".\\{wrapper}" if wrapper else "mvn"
            rec.append(RecommendedCommand(
                command=f"{mvn_bin} package",
                working_directory=root_str,
                explanation="Builds and packages the Maven project.",
                evidence_source="pom.xml",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))
        if "Gradle" in detection_result.build_tools or any(f in files for f in ("build.gradle", "build.gradle.kts")):
            wrapper = self._has_wrapper(root, detection_result, ("gradlew.bat", "gradlew"))
            gr_bin = f".\\{wrapper}" if wrapper else "gradle"
            rec.append(RecommendedCommand(
                command=f"{gr_bin} build",
                working_directory=root_str,
                explanation="Builds the Gradle project.",
                evidence_source="build.gradle",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # C / C++ (CMake, Make, Meson) - do not assume build dir already exists
        if "CMakeLists.txt" in files or "CMakeLists.txt" in markers:
            rec.append(RecommendedCommand(
                command="cmake -B build && cmake --build build",
                working_directory=root_str,
                explanation="Configures CMake into a 'build' directory and compiles the project.",
                evidence_source="CMakeLists.txt",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.90,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))
        if "Makefile" in files or "Makefile" in markers:
            make_targets = build_cfg.get("make_targets", [])
            target = "all" if "all" in make_targets else (make_targets[0] if make_targets else "")
            cmd_txt = f"make {target}".strip()
            rec.append(RecommendedCommand(
                command=cmd_txt,
                working_directory=root_str,
                explanation="Builds the project using Makefile.",
                evidence_source="Makefile",
                evidence_category=EvidenceCategory.PROJECT_DEFINED if target else EvidenceCategory.CONVENTIONAL,
                confidence=0.88,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))
        if "meson.build" in files or "meson.build" in markers:
            rec.append(RecommendedCommand(
                command="meson setup build && meson compile -C build",
                working_directory=root_str,
                explanation="Configures Meson into 'build' and compiles targets.",
                evidence_source="meson.build",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.88,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # Flutter / Dart
        if "pubspec.yaml" in files or "pubspec.yaml" in markers:
            is_flutter = bool(build_cfg.get("flutter_project")) or "Flutter" in detection_result.frameworks
            if is_flutter:
                rec.append(RecommendedCommand(
                    command="flutter build apk",
                    working_directory=root_str,
                    explanation="Builds a release/debug Flutter APK artifact (specify target platform as needed).",
                    evidence_source="pubspec.yaml",
                    evidence_category=EvidenceCategory.INFERRED,
                    confidence=0.78,
                    risk_level=CommandRiskLevel.MEDIUM,
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        # .NET
        dotnet_files = [f for f in files.union(markers) if f.endswith((".csproj", ".fsproj", ".sln"))]
        if dotnet_files:
            rec.append(RecommendedCommand(
                command="dotnet build",
                working_directory=root_str,
                explanation="Compiles the .NET project.",
                evidence_source=dotnet_files[0],
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.92,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[_ARBITRARY_CODE_WARNING],
            ))

        # Docker
        if "Dockerfile" in files or "Dockerfile" in markers:
            alt.append(RecommendedCommand(
                command="docker build -t app-image .",
                working_directory=root_str,
                explanation="Builds a container image from Dockerfile (choose your preferred image tag).",
                evidence_source="Dockerfile",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.85,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=["Requires Docker Engine to be installed and running."],
            ))

        # Subproject builds
        for sp in subprojects:
            if "build" in sp.scripts:
                pm = sp.package_manager or "npm"
                rec.append(RecommendedCommand(
                    command=self._js_script_command(pm, "build"),
                    working_directory=sp.working_directory,
                    explanation=f"Runs declared 'build' script in '{sp.relative_path}'.",
                    evidence_source=f"{sp.relative_path}/package.json",
                    evidence_category=EvidenceCategory.PROJECT_DEFINED,
                    confidence=0.90,
                    risk_level=self._script_risk_level("build", sp.scripts["build"]),
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        if rec or alt:
            explanations.append("Identified build command(s) from project build configuration.")
        else:
            explanations.append("No build manifest or build script was found in this project.")

        return rec, alt, explanations

    def _handle_train_model(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str]]:
        rec: List[RecommendedCommand] = []
        alt: List[RecommendedCommand] = []
        explanations: List[str] = []
        root_str = str(root)

        train_candidates = ("train.py", "training.py", "train_model.py")
        eval_candidates = ("evaluate.py", "inference.py", "predict.py")

        found_train: Optional[str] = None
        for cand in train_candidates:
            if cand in analysis_result.entry_points or (root / cand).is_file() or (root / "scripts" / cand).is_file():
                found_train = cand if (root / cand).is_file() or cand in analysis_result.entry_points else f"scripts/{cand}"
                break

        found_eval: Optional[str] = None
        for cand in eval_candidates:
            if cand in analysis_result.entry_points or (root / cand).is_file() or (root / "scripts" / cand).is_file():
                found_eval = cand if (root / cand).is_file() or cand in analysis_result.entry_points else f"scripts/{cand}"
                break

        # Documented training commands first
        if analysis_result.documented_run_instructions:
            for dc in self._extract_commands_from_doc(analysis_result.documented_run_instructions):
                if "train" in dc.lower():
                    rec.append(RecommendedCommand(
                        command=dc,
                        working_directory=root_str,
                        explanation="Training command explicitly documented in project README.",
                        evidence_source="README",
                        evidence_category=EvidenceCategory.DOCUMENTED,
                        confidence=0.85,
                        risk_level=CommandRiskLevel.MEDIUM,
                        warnings=[_ARBITRARY_CODE_WARNING],
                    ))

        if found_train:
            if not any(found_train in c.command for c in rec):
                rec.append(RecommendedCommand(
                    command=f"python {found_train}",
                    working_directory=root_str,
                    explanation=(
                        f"Detected potential ML training script '{found_train}'. "
                        "Inspect required CLI flags, dataset paths, and hyperparameters before running."
                    ),
                    evidence_source=found_train,
                    evidence_category=EvidenceCategory.INFERRED,
                    confidence=0.68,
                    risk_level=CommandRiskLevel.MEDIUM,
                    warnings=[
                        _ARBITRARY_CODE_WARNING,
                        "A filename alone does not prove required CLI arguments, dataset paths, or model configs.",
                    ],
                ))

        if found_eval:
            alt.append(RecommendedCommand(
                command=f"python {found_eval}",
                working_directory=root_str,
                explanation=f"Detected evaluation/inference script '{found_eval}'.",
                evidence_source=found_eval,
                evidence_category=EvidenceCategory.INFERRED,
                confidence=0.65,
                risk_level=CommandRiskLevel.MEDIUM,
                warnings=[
                    _ARBITRARY_CODE_WARNING,
                    "Verify required model checkpoint and input arguments before running.",
                ],
            ))

        if rec:
            explanations.append("Discovered ML training workflow from project scripts/documentation without inventing CLI arguments.")
        else:
            explanations.append(
                "No ML training entry point (such as train.py, training.py, or train_model.py) or documented training command was found."
            )

        return rec, alt, explanations

    def _handle_list_scripts(
        self,
        root: Path,
        analysis_result: ProjectAnalysisResult,
        subprojects: List[SubprojectInfo],
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str]]:
        rec: List[RecommendedCommand] = []
        explanations: List[str] = []

        if analysis_result.available_scripts:
            pm = "npm"
            for name, body in analysis_result.available_scripts.items():
                rec.append(RecommendedCommand(
                    command=self._js_script_command(pm, name),
                    working_directory=str(root),
                    explanation=f"Declared script '{name}': {body}",
                    evidence_source="package.json",
                    evidence_category=EvidenceCategory.PROJECT_DEFINED,
                    confidence=0.95,
                    risk_level=self._script_risk_level(name, body),
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        for sp in subprojects:
            pm = sp.package_manager or "npm"
            for name, body in sp.scripts.items():
                rec.append(RecommendedCommand(
                    command=self._js_script_command(pm, name),
                    working_directory=sp.working_directory,
                    explanation=f"Declared script '{name}' in '{sp.relative_path}': {body}",
                    evidence_source=f"{sp.relative_path}/package.json",
                    evidence_category=EvidenceCategory.PROJECT_DEFINED,
                    confidence=0.92,
                    risk_level=self._script_risk_level(name, body),
                    warnings=[_ARBITRARY_CODE_WARNING],
                ))

        if rec:
            explanations.append(f"Listed {len(rec)} declared project script(s) as inspectable data.")
        else:
            explanations.append("No declared scripts were found in package manifests.")

        return rec, [], explanations

    def _handle_check_configuration(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str]]:
        rec: List[RecommendedCommand] = []
        explanations: List[str] = []
        root_str = str(root)

        if "Python" in detection_result.detected_languages:
            rec.append(RecommendedCommand(
                command="python --version",
                working_directory=root_str,
                explanation="Checks the active Python interpreter version.",
                evidence_source="Python project detection",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.90,
                risk_level=CommandRiskLevel.LOW,
            ))
        if "JavaScript" in detection_result.detected_languages or "TypeScript" in detection_result.detected_languages:
            rec.append(RecommendedCommand(
                command="node --version",
                working_directory=root_str,
                explanation="Checks the active Node.js runtime version.",
                evidence_source="package.json",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.90,
                risk_level=CommandRiskLevel.LOW,
            ))
        if detection_result.has_git:
            rec.append(RecommendedCommand(
                command="git status",
                working_directory=root_str,
                explanation="Checks the current Git repository status (read-only).",
                evidence_source=".git",
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.90,
                risk_level=CommandRiskLevel.LOW,
            ))

        langs = ", ".join(detection_result.detected_languages) or "None"
        fws = ", ".join(detection_result.frameworks) or "None"
        explanations.append(
            f"Detected languages: {langs}. Frameworks: {fws}. Analyzed files: {', '.join(analysis_result.files_analyzed) or 'None'}."
        )
        return rec, [], explanations

    def _handle_debug_startup(
        self,
        root: Path,
        detection_result: ProjectDetectionResult,
        analysis_result: ProjectAnalysisResult,
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str]]:
        rec, alt, explanations = self._handle_check_configuration(root, detection_result, analysis_result)
        explanations.append(
            "Verify runtime versions, confirm dependencies are installed, and review entry-point configuration."
        )
        return rec, alt, explanations

    def _handle_create_directory(
        self,
        user_request: str,
        root: Path,
        target_os: str,
        target_shell: str,
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str], bool, Optional[str], Dict[str, Any]]:
        """Extracts directory name via EntityExtractor and generates OS/shell-specific creation command."""
        root_str = str(root)
        shell_l = target_shell.lower()
        ev_source = f"OS/Shell Policy ({target_os} / {target_shell}) + EntityExtractor"

        extraction = self.entity_extractor.extract(user_request, "CREATE_DIRECTORY")
        folder_name: Optional[str] = None
        for ent in extraction.entities:
            if ent.entity_type in ("DIRECTORY_NAME", "PATH", "QUOTED_TEXT"):
                folder_name = ent.value.strip().strip('"').strip("'").rstrip(".,!?;:")
                break

        if not folder_name:
            return (
                [],
                [],
                ["Directory name could not be extracted from the request."],
                True,
                "What should the new folder or directory be named?",
                {},
            )

        if ".." in Path(folder_name).parts or re.search(r'[<>:"|?*\r\n`$&;]', folder_name):
            return (
                [],
                [],
                [f"Security: Rejected unsafe directory name '{folder_name}'."],
                False,
                None,
                {},
            )

        entities = {"DIRECTORY_NAME": folder_name}
        if shell_l == "powershell":
            cmd_str = f'New-Item -ItemType Directory -Name "{folder_name}"'
            expl = f'Creates a new directory named "{folder_name}" in the current working directory using PowerShell.'
        elif shell_l == "cmd":
            cmd_str = f'mkdir "{folder_name}"'
            expl = f'Creates a new directory named "{folder_name}" using Windows CMD.'
        else:
            cmd_str = f'mkdir "{folder_name}"'
            expl = f'Creates a new directory named "{folder_name}" in the current working directory.'

        rec = [
            RecommendedCommand(
                command=cmd_str,
                working_directory=root_str,
                explanation=expl,
                evidence_source=ev_source,
                evidence_category=EvidenceCategory.CONVENTIONAL,
                confidence=0.95,
                risk_level=CommandRiskLevel.MEDIUM,
            )
        ]
        return rec, [], [expl], False, None, entities

    def _handle_general_terminal_command(
        self,
        user_request: str,
        root: Path,
        target_os: str,
        target_shell: str,
    ) -> Tuple[List[RecommendedCommand], List[RecommendedCommand], List[str], bool, Optional[str], Dict[str, Any]]:
        """Generates OS/shell-aware general-purpose terminal commands across all 14 categories."""
        lower = user_request.lower()
        root_str = str(root)
        shell_l = target_shell.lower()
        is_ps = shell_l == "powershell"
        is_cmd = shell_l == "cmd"
        is_win = target_os.lower().startswith("win") or is_ps or is_cmd
        ev_source = f"OS/Shell Policy ({target_os} / {target_shell})"
        entities: Dict[str, Any] = {}

        def _make(cmd_str: str, expl: str, risk: CommandRiskLevel = CommandRiskLevel.LOW, conf: float = 0.94):
            return (
                [RecommendedCommand(
                    command=cmd_str,
                    working_directory=root_str,
                    explanation=expl,
                    evidence_source=ev_source,
                    evidence_category=EvidenceCategory.CONVENTIONAL,
                    confidence=conf,
                    risk_level=risk,
                )],
                [],
                [expl],
                False,
                None,
                entities,
            )

        def _clarify(msg: str, reason: str):
            return [], [], [reason], True, msg, entities

        # 1. Version checks
        if re.search(r"\bversion\b", lower):
            version_map = [
                (r"\bpython3?\b", "python", "python --version", "Checks the active Python interpreter version."),
                (r"\bnode(\.?js)?\b", "node", "node --version", "Checks the installed Node.js runtime version."),
                (r"\bgit\b", "git", "git --version", "Checks the installed Git CLI version."),
                (r"\bdocker\b", "docker", "docker --version", "Checks the installed Docker CLI version."),
                (r"\bnpm\b", "npm", "npm --version", "Checks the installed npm package manager version."),
                (r"\bpip3?\b", "pip", "pip --version", "Checks the installed pip package manager version."),
                (r"\bjava\b", "java", "java --version", "Checks the installed Java runtime version."),
                (r"\bdotnet\b", "dotnet", "dotnet --version", "Checks the installed .NET SDK version."),
                (r"\bflutter\b", "flutter", "flutter --version", "Checks the installed Flutter SDK version."),
                (r"\bgo\b", "go", "go version", "Checks the installed Go toolchain version."),
                (r"\brust(c)?\b", "rustc", "rustc --version", "Checks the installed Rust compiler version."),
            ]
            for pat, tool, cmd_str, expl in version_map:
                if re.search(pat, lower):
                    entities["tool"] = tool
                    return _make(cmd_str, expl, CommandRiskLevel.LOW, 0.95)
            return _clarify("Which application or runtime version would you like to check (e.g., Python, Node.js, Git)?", "Application name is missing for version check.")

        # 2. Python venv & pip list
        if re.search(r"\b(virtual\s+environment|venv)\b", lower):
            return _make("python -m venv .venv", "Creates an isolated Python virtual environment in '.venv'.", CommandRiskLevel.MEDIUM, 0.94)
        if re.search(r"\binstalled\s+python\s+packages\b|\bpip\s+list\b", lower):
            return _make("python -m pip list", "Lists all Python packages installed in the active environment.", CommandRiskLevel.LOW, 0.94)

        # 3. Git operations
        if re.search(r"\b(git|commits?|uncommitted|branch)\b", lower):
            if re.search(r"\b(create|new|make)\b", lower) and re.search(r"\bbranch\b", lower):
                br_m = re.search(r"\bbranch\s+(?:called|named)?\s*([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
                if not br_m:
                    return _clarify("What should the new Git branch be named?", "Branch name is missing.")
                br = br_m.group(1).rstrip(".,!?;:")
                entities["branch"] = br
                return _make(f"git checkout -b {br}", f"Creates and switches to a new Git branch named '{br}'.", CommandRiskLevel.MEDIUM, 0.93)
            if re.search(r"\bcommits?\b", lower):
                return _make("git log -n 10 --oneline", "Displays the 10 most recent Git commits in compact form.", CommandRiskLevel.LOW, 0.93)
            if re.search(r"\bbranch\b", lower):
                return _make("git branch --show-current", "Displays the name of the currently checked-out Git branch.", CommandRiskLevel.LOW, 0.95)
            return _make("git status", "Shows uncommitted changes and working tree status in Git.", CommandRiskLevel.LOW, 0.94)

        # 4. Navigation
        if re.search(r"\b(where\s+am\s+i|current\s+(directory|folder|path|dir)|working\s+(directory|folder|path)|present\s+working\s+directory|pwd)\b", lower):
            cmd = "Get-Location" if is_ps else ("cd" if is_cmd else "pwd")
            return _make(cmd, "Displays the full path of the current working directory.", CommandRiskLevel.LOW, 0.95)

        if re.search(r"\b(one\s+directory\s+up|parent\s+directory|go\s+up)\b", lower):
            cmd = "Set-Location .." if is_ps else "cd .."
            return _make(cmd, "Moves one directory level up to the parent folder.", CommandRiskLevel.LOW, 0.94)

        if re.search(r"\b(move\s+into|change\s+directory\s+to|navigate\s+to|go\s+into|cd\s+into)\b", lower):
            dir_m = re.search(r"\b(?:into|to)\s+(?:the\s+)?([a-zA-Z0-9_\-./\\]+)(?:\s+folder|\s+directory)?", user_request, re.IGNORECASE)
            if not dir_m:
                return _clarify("Which directory would you like to navigate into?", "Target directory missing.")
            target_dir = dir_m.group(1)
            entities["DIRECTORY_NAME"] = target_dir
            cmd = f"Set-Location {target_dir}" if is_ps else f"cd {target_dir}"
            return _make(cmd, f"Changes the current working directory to '{target_dir}'.", CommandRiskLevel.LOW, 0.92)

        # 5. Listing files (including hidden)
        if re.search(r"\bhidden\s+files?\b", lower):
            cmd = "Get-ChildItem -Force" if is_ps else ("dir /a" if is_cmd else "ls -la")
            return _make(cmd, "Lists all files and folders in the current directory, including hidden files.", CommandRiskLevel.LOW, 0.95)

        if re.search(r"\b(list|show)\b", lower) and re.search(r"\b(files?|folders?|directories)\b", lower) and not re.search(r"\b(python|javascript|typescript|json|markdown|yaml|text)\b|\.[a-z0-9]{1,5}\b", lower):
            cmd = "Get-ChildItem" if is_ps else ("dir" if is_cmd else "ls -la")
            return _make(cmd, "Lists all files and subdirectories in the current directory.", CommandRiskLevel.LOW, 0.94)

        # 6. File operations (create file, copy, rename/move, delete)
        if re.search(r"\b(empty\s+file|create\s+(a\s+|an\s+)?file|make\s+(an?\s+)?(empty\s+)?file|touch)\b", lower):
            fm = re.search(
                r"\b(?:called|named)\s+([a-zA-Z0-9_\-./]+)|\bfile\s+(?!called\b|named\b)([a-zA-Z0-9_\-./]+)",
                user_request,
                re.IGNORECASE,
            )
            if not fm:
                return _clarify("What should the new file be named?", "Filename missing.")
            fname = (fm.group(1) or fm.group(2)).rstrip(".,!?;:")
            entities["FILE_NAME"] = fname
            cmd = f'New-Item -ItemType File -Name "{fname}"' if is_ps else (f'type nul > "{fname}"' if is_cmd else f'touch "{fname}"')
            return _make(cmd, f"Creates an empty file named '{fname}'.", CommandRiskLevel.MEDIUM, 0.93)

        if re.search(r"\bcopy\b", lower):
            cm = re.search(r"\bcopy\s+([a-zA-Z0-9_\-./]+)\s+(?:to|into)\s+(?:the\s+)?([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if not cm:
                return _clarify("What file would you like to copy, and where should it be copied?", "Source or destination missing.")
            src, dst = cm.group(1), cm.group(2)
            entities["source"] = src
            entities["destination"] = dst
            cmd = f'Copy-Item "{src}" -Destination "{dst}"' if is_ps else (f'copy "{src}" "{dst}"' if is_cmd else f'cp "{src}" "{dst}"')
            return _make(cmd, f"Copies '{src}' to '{dst}'.", CommandRiskLevel.MEDIUM, 0.92)

        if re.search(r"\b(rename|move)\b", lower):
            if re.search(r"\bmove\s+this\b", lower):
                return _clarify("What file or folder would you like to move, and what is the destination?", "Ambiguous move target.")
            rm = re.search(r"\b(?:rename|move)\s+([a-zA-Z0-9_\-./]+)\s+(?:to|into)\s+([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if not rm:
                return _clarify("What file or folder would you like to move/rename, and what is the target?", "Source or target missing.")
            src, dst = rm.group(1).rstrip(".,!?;:"), rm.group(2).rstrip(".,!?;:")
            entities["source"] = src
            entities["destination"] = dst
            if re.search(r"\brename\b", lower):
                cmd = f'Rename-Item "{src}" "{dst}"' if is_ps else (f'ren "{src}" "{dst}"' if is_cmd else f'mv "{src}" "{dst}"')
            else:
                cmd = f'Move-Item "{src}" -Destination "{dst}"' if is_ps else (f'move "{src}" "{dst}"' if is_cmd else f'mv "{src}" "{dst}"')
            return _make(cmd, f"Moves or renames '{src}' to '{dst}'.", CommandRiskLevel.MEDIUM, 0.92)

        if re.search(r"\b(delete|remove)\b", lower):
            if re.search(r"\b(delete|remove)\s+(it|this|that)\b", lower):
                return _clarify("Which file or folder would you like to delete?", "Ambiguous deletion target.")
            dm = re.search(r"\b(?:delete|remove)\s+(?:the\s+(?:file|folder)\s+)?([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if not dm:
                return _clarify("Which file or folder would you like to delete?", "Deletion target missing.")
            tgt = dm.group(1)
            entities["target"] = tgt
            cmd = f'Remove-Item "{tgt}"' if is_ps else (f'del "{tgt}"' if is_cmd else f'rm "{tgt}"')
            return _make(cmd, f"Deletes '{tgt}' (HIGH risk destructive operation).", CommandRiskLevel.HIGH, 0.90)

        # 7. Viewing files
        if re.search(r"\b(first|last)\s+(\d+)\s+lines\b", lower):
            lm = re.search(r"\b(first|last)\s+(\d+)\s+lines\s+of\s+([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if lm:
                pos, n, fn = lm.group(1).lower(), lm.group(2), lm.group(3)
                entities["FILE_NAME"] = fn
                entities["lines"] = int(n)
                if is_ps:
                    flag = "-Head" if pos == "first" else "-Tail"
                    cmd = f'Get-Content "{fn}" {flag} {n}'
                elif is_cmd:
                    cmd = f'more "{fn}"'
                else:
                    tool = "head" if pos == "first" else "tail"
                    cmd = f'{tool} -n {n} "{fn}"'
                return _make(cmd, f"Displays the {pos} {n} lines of '{fn}'.", CommandRiskLevel.LOW, 0.92)

        if re.search(r"\b(contents?\s+of|read|view)\b", lower):
            vm = re.search(r"\b(?:contents?\s+of|read|view)\s+(?:the\s+file\s+)?([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if vm:
                fn = vm.group(1)
                entities["FILE_NAME"] = fn
                cmd = f'Get-Content "{fn}"' if is_ps else (f'type "{fn}"' if is_cmd else f'cat "{fn}"')
                return _make(cmd, f"Displays the contents of '{fn}'.", CommandRiskLevel.LOW, 0.93)

        # 8. Searching (text inside files, where tool installed, find files)
        if re.search(r"\bwhere\s+([a-zA-Z0-9_\-]+)\s+is\s+installed\b", lower):
            wm = re.search(r"\bwhere\s+([a-zA-Z0-9_\-]+)\s+is\s+installed\b", user_request, re.IGNORECASE)
            tool = wm.group(1).lower() if wm else "python"
            entities["tool"] = tool
            cmd = f"Get-Command {tool}" if is_ps else (f"where {tool}" if is_cmd else f"which {tool}")
            return _make(cmd, f"Locates the installed executable path for '{tool}'.", CommandRiskLevel.LOW, 0.94)

        if re.search(r"\bsearch\s+for\s+(?:the\s+word\s+)?", lower):
            sm = re.search(r"\bsearch\s+for\s+(?:the\s+word\s+)?['\"]?([a-zA-Z0-9_\-]+)['\"]?", user_request, re.IGNORECASE)
            if not sm:
                return _clarify("What text or pattern would you like to search for?", "Search keyword missing.")
            kw = sm.group(1)
            entities["keyword"] = kw
            cmd = (
                f'Select-String -Path * -Pattern "{kw}" -Recurse'
                if is_ps
                else (f'findstr /s /i "{kw}" *.*' if is_cmd else f'grep -rn "{kw}" .')
            )
            return _make(cmd, f"Searches recursively for '{kw}' across files.", CommandRiskLevel.LOW, 0.93)

        # 9. Permissions
        if re.search(r"\b(permissions?|executable|chmod|acl)\b", lower):
            pm = re.search(r"\b([a-zA-Z0-9_\-./]+\.[a-zA-Z0-9]+)\b", user_request)
            tgt = pm.group(1) if pm else "script.sh"
            entities["FILE_NAME"] = tgt
            if re.search(r"\b(make\s+.*executable|grant|change|chmod)\b", lower):
                cmd = f'icacls "{tgt}" /grant Everyone:RX' if is_win else f'chmod +x "{tgt}"'
                return _make(cmd, f"Grants execute permissions on '{tgt}' (HIGH risk permission change).", CommandRiskLevel.HIGH, 0.88)
            cmd = f'Get-Acl "{tgt}"' if is_ps else (f'icacls "{tgt}"' if is_cmd else f'ls -l "{tgt}"')
            return _make(cmd, f"Displays file permissions for '{tgt}'.", CommandRiskLevel.LOW, 0.90)

        # 10. System & Processes
        if re.search(r"\b(running\s+processes?|processes)\b", lower) and not re.search(r"\bport\b", lower):
            cmd = "Get-Process" if is_ps else ("tasklist" if is_cmd else "ps aux")
            return _make(cmd, "Lists currently running system processes.", CommandRiskLevel.LOW, 0.94)
        if re.search(r"\b(system\s+info|system\s+information)\b", lower):
            cmd = "Get-ComputerInfo" if is_ps else ("systeminfo" if is_cmd else "uname -a")
            return _make(cmd, "Displays operating system and hardware summary.", CommandRiskLevel.LOW, 0.93)
        if re.search(r"\benvironment\s+variables?\b", lower):
            cmd = "Get-ChildItem Env:" if is_ps else ("set" if is_cmd else "env")
            return _make(cmd, "Lists current environment variables.", CommandRiskLevel.LOW, 0.93)
        if re.search(r"\b(disk\s+space|free\s+space|storage\s+space|available\s+disk|drive\s+space)\b", lower):
            cmd = "Get-PSDrive -PSProvider FileSystem" if is_ps else ("wmic logicaldisk get size,freespace,caption" if is_cmd else "df -h")
            return _make(cmd, "Displays available and used disk space for mounted filesystem drives.", CommandRiskLevel.LOW, 0.94)

        # 11. Networking
        if re.search(r"\b(reachable|ping)\b", lower):
            hm = re.search(r"\b([a-zA-Z0-9\-]+\.[a-zA-Z0-9\-.]+)\b", user_request)
            if not hm:
                return _clarify("Which hostname or IP address would you like to ping?", "Target host missing.")
            host = hm.group(1)
            entities["host"] = host
            cmd = f"Test-Connection {host} -Count 4" if is_ps else (f"ping {host}" if is_cmd else f"ping -c 4 {host}")
            return _make(cmd, f"Checks network reachability to '{host}'.", CommandRiskLevel.LOW, 0.94)

        if re.search(r"\bip\s+address\b", lower):
            cmd = "Get-NetIPAddress" if is_ps else ("ipconfig" if is_cmd else ("ifconfig" if shell_l == "zsh" else "ip addr"))
            return _make(cmd, "Displays local network interface IP addresses.", CommandRiskLevel.LOW, 0.94)

        if re.search(r"\bport\b", lower):
            port_m = re.search(r"\bport\s*(?:#|:)?\s*(\d{1,5})\b", lower)
            if not port_m:
                return _clarify("Which port number would you like to inspect (e.g., 8765)?", "Port number is missing.")
            port_num = int(port_m.group(1))
            if port_num < 1 or port_num > 65535:
                return _clarify("Please provide a valid TCP port number between 1 and 65535.", f"Invalid port number {port_num}.")
            entities["port"] = port_num
            cmd = f"Get-NetTCPConnection -LocalPort {port_num}" if is_ps else (f"netstat -ano | findstr :{port_num}" if is_cmd else f"lsof -i :{port_num}")
            return _make(cmd, f"Inspects active TCP connections and owning process IDs on port {port_num}.", CommandRiskLevel.LOW, 0.93)

        # 12. Archives
        if re.search(r"\b(compress|zip)\b", lower):
            zm = re.search(r"\b(?:compress|zip)\s+(?:the\s+)?([a-zA-Z0-9_\-./]+)(?:\s+folder)?\s+(?:into|to)\s+([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if zm:
                src, dst = zm.group(1), zm.group(2)
                entities["source"] = src
                entities["destination"] = dst
                cmd = f'Compress-Archive -Path "{src}" -DestinationPath "{dst}"' if is_ps else (f'tar -a -cf "{dst}" "{src}"' if is_cmd else f'zip -r "{dst}" "{src}"')
                return _make(cmd, f"Compresses '{src}' into archive '{dst}'.", CommandRiskLevel.MEDIUM, 0.91)

        if re.search(r"\b(extract|unzip)\b", lower):
            um = re.search(r"\b(?:extract|unzip)\s+([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if um:
                arc = um.group(1)
                entities["archive"] = arc
                cmd = f'Expand-Archive -Path "{arc}" -DestinationPath "."' if is_ps else (f'tar -xf "{arc}"' if is_cmd else f'unzip "{arc}"')
                return _make(cmd, f"Extracts archive '{arc}' into the current directory.", CommandRiskLevel.MEDIUM, 0.91)

        # 13. Text processing & shell utilities
        if re.search(r"\bcount\s+lines\b", lower):
            cm = re.search(r"\bin\s+([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if cm:
                fn = cm.group(1)
                entities["FILE_NAME"] = fn
                cmd = f'(Get-Content "{fn}" | Measure-Object -Line).Lines' if is_ps else (f'find /c /v "" "{fn}"' if is_cmd else f'wc -l "{fn}"')
                return _make(cmd, f"Counts the number of lines in '{fn}'.", CommandRiskLevel.LOW, 0.92)

        if re.search(r"\bsort\s+lines\b", lower):
            sm = re.search(r"\bin\s+([a-zA-Z0-9_\-./]+)", user_request, re.IGNORECASE)
            if sm:
                fn = sm.group(1)
                entities["FILE_NAME"] = fn
                cmd = f'Get-Content "{fn}" | Sort-Object' if is_ps else f'sort "{fn}"'
                return _make(cmd, f"Sorts the lines in '{fn}'.", CommandRiskLevel.LOW, 0.92)

        if re.search(r"\bclear\s+(the\s+)?(terminal|screen)\b", lower):
            cmd = "Clear-Host" if is_ps else ("cls" if is_cmd else "clear")
            return _make(cmd, "Clears the terminal screen.", CommandRiskLevel.LOW, 0.95)

        if re.search(r"\bcommand\s+history\b", lower):
            cmd = "Get-History" if is_ps else ("doskey /history" if is_cmd else "history")
            return _make(cmd, "Displays recent shell command history.", CommandRiskLevel.LOW, 0.93)

        # 14. Find files by extension
        ext_map = {
            "python": "*.py",
            "javascript": "*.js",
            "typescript": "*.ts",
            "json": "*.json",
            "markdown": "*.md",
            "yaml": "*.yaml",
            "text": "*.txt",
        }
        detected_filter: Optional[str] = None
        ext_m = re.search(r"(?:\*?)(\.[a-z0-9]{1,5})\b", lower)
        if ext_m:
            detected_filter = f"*{ext_m.group(1)}"
        else:
            for lang_kw, glob_pat in ext_map.items():
                if re.search(rf"\b{lang_kw}\s+files?\b", lower):
                    detected_filter = glob_pat
                    break

        if detected_filter:
            entities["EXTENSION"] = detected_filter
            cmd = (
                f"Get-ChildItem -Recurse -Filter {detected_filter}"
                if is_ps
                else (f"dir /s /b {detected_filter}" if is_cmd else f"find . -name '{detected_filter}'")
            )
            return _make(cmd, f"Recursively finds all files matching '{detected_filter}' in the current directory tree.", CommandRiskLevel.LOW, 0.93)

        return _clarify("Which file type, command, or target would you like to inspect?", "File search criteria unclear.")

    # --------------------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------------------

    def _extract_commands_from_doc(self, doc_text: str) -> List[str]:
        """Extracts inline or fenced command snippets safely from README text."""
        candidates: List[str] = []
        # Match backticked commands like `pip install -r requirements.txt`
        for m in re.findall(r"`([^`\n]+)`", doc_text):
            cmd = m.strip()
            if len(cmd) < 3 or len(cmd) > 120:
                continue
            if self._is_safe_documented_command(cmd) and any(
                cmd.startswith(prefix)
                for prefix in ("python ", "pip ", "npm ", "pnpm ", "yarn ", "bun ", "pytest", "mvn ", "gradle ", "flutter ", "dart ", "dotnet ", "docker ", "cmake ", "make ")
            ):
                if cmd not in candidates:
                    candidates.append(cmd)
        return candidates

    def _compute_overall_risk(
        self,
        rec_cmds: List[RecommendedCommand],
        alt_cmds: List[RecommendedCommand],
    ) -> CommandRiskLevel:
        all_cmds = rec_cmds + alt_cmds
        if not all_cmds:
            return CommandRiskLevel.LOW
        if any(c.risk_level == CommandRiskLevel.HIGH for c in all_cmds):
            return CommandRiskLevel.HIGH
        if any(c.risk_level == CommandRiskLevel.MEDIUM for c in all_cmds):
            return CommandRiskLevel.MEDIUM
        return CommandRiskLevel.LOW

    def _compute_overall_confidence(
        self,
        task_conf: float,
        rec_cmds: List[RecommendedCommand],
        alt_cmds: List[RecommendedCommand],
        requires_clarification: bool,
    ) -> float:
        if not rec_cmds and not alt_cmds:
            return min(task_conf, 0.4)
        best_cmd_conf = max((c.confidence for c in rec_cmds + alt_cmds), default=0.5)
        score = (task_conf * 0.4) + (best_cmd_conf * 0.6)
        if requires_clarification:
            score = min(score, 0.65)
        return max(0.0, min(1.0, score))
