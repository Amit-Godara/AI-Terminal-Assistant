"""Project command recommendation service (Phase 15)."""

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Union

import config
from core.project_command_engine import (
    ProjectCommandEngine,
    ProjectCommandRecommendation,
)
from services.project_service import ProjectService
from utils.history import HistoryManager


class RecommendationService:
    """Service wrapper around Phase 12 ProjectCommandEngine."""

    def __init__(
        self,
        project_service: ProjectService,
        command_engine: Optional[ProjectCommandEngine] = None,
        history_manager: Optional[HistoryManager] = None,
    ) -> None:
        self.project_service = project_service
        self.command_engine = command_engine or ProjectCommandEngine()
        self.history_manager = history_manager or HistoryManager(config.COMMAND_HISTORY_PATH)

    def recommend(
        self,
        user_request: str,
        project_path: Optional[Union[str, Path]] = None,
        target_os: Optional[str] = None,
        target_shell: Optional[str] = None,
    ) -> Tuple[bool, Optional[ProjectCommandRecommendation], Optional[str]]:
        if project_path is not None:
            ok, resolved, err = self.project_service.context.validate_directory(project_path)
            if not ok or resolved is None:
                return False, None, err
            det = self.project_service.context.detector.detect(resolved)
            ana = self.project_service.context.analyzer.analyze(resolved)
            auth_root = resolved
        else:
            curr = self.project_service.get_current()
            if not curr["has_active_project"]:
                return False, None, "No active project selected and no project_path provided."
            det = curr["detection_result"]
            ana = curr["analysis_result"]
            auth_root = Path(curr["project_root"])

        rec = self.command_engine.recommend(
            user_request=user_request,
            detection_result=det,
            analysis_result=ana,
            authorized_project_root=auth_root,
            target_os=target_os,
            target_shell=target_shell,
        )

        # Log recommendation event (distinct from execution)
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
        return True, rec, None
