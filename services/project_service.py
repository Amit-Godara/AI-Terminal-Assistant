"""Project detection, analysis, and context management service (Phase 15)."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from core.interactive_terminal import ProjectContextManager
from core.project_detector import ProjectDetectionResult
from core.project_analyzer import ProjectAnalysisResult


class ProjectService:
    """Thin service wrapper around Phase 10, 11, and 14 project context management."""

    def __init__(
        self,
        context_manager: Optional[ProjectContextManager] = None,
        on_project_switched: Optional[Callable[[], None]] = None,
    ) -> None:
        self.context = context_manager or ProjectContextManager()
        self._on_project_switched = on_project_switched

    def detect(self, project_path: Union[str, Path]) -> Tuple[bool, Optional[ProjectDetectionResult], Optional[str]]:
        ok, resolved, err = self.context.validate_directory(project_path)
        if not ok or resolved is None:
            return False, None, err
        result = self.context.detector.detect(resolved)
        return True, result, None

    def analyze(self, project_path: Union[str, Path]) -> Tuple[bool, Optional[ProjectAnalysisResult], Optional[str]]:
        ok, resolved, err = self.context.validate_directory(project_path)
        if not ok or resolved is None:
            return False, None, err
        result = self.context.analyzer.analyze(resolved)
        return True, result, None

    def get_current(self) -> Dict[str, Any]:
        if self.context.authorized_project_root is None:
            return {
                "has_active_project": False,
                "project_root": None,
                "project_name": None,
                "detection_result": None,
                "analysis_result": None,
            }
        proj_name = (
            self.context.analysis_result.project_name
            if self.context.analysis_result and self.context.analysis_result.project_name
            else self.context.authorized_project_root.name
        )
        return {
            "has_active_project": True,
            "project_root": str(self.context.authorized_project_root),
            "project_name": proj_name,
            "detection_result": self.context.detection_result,
            "analysis_result": self.context.analysis_result,
        }

    def switch_project(self, project_path: Union[str, Path]) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        ok, err = self.context.select_project(project_path)
        if not ok:
            return False, {}, err
        if self._on_project_switched is not None:
            self._on_project_switched()
        return True, self.get_current(), None
