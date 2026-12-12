"""Execution preview and status service (Phase 15).

STRICT SECURITY POLICY:
- Reuses Phase 13.1 ProjectExecutionEngine(require_trusted_callback=True).
- HTTP clients may request previews, inspect preview status, or cancel previews.
- HTTP clients CANNOT approve or execute commands. Trusted human approval
  remains exclusively within the interactive terminal.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import config
from core.project_command_engine import ProjectCommandRecommendation
from core.project_execution_engine import (
    ProjectExecutionEngine,
    ExecutionPreview,
    ExecutionStatus,
)
from services.project_service import ProjectService
from services.recommendation_service import RecommendationService


class ExecutionService:
    """Manages execution previews and status without allowing HTTP-based approval."""

    def __init__(
        self,
        project_service: ProjectService,
        recommendation_service: RecommendationService,
        execution_engine: Optional[ProjectExecutionEngine] = None,
    ) -> None:
        self.project_service = project_service
        self.recommendation_service = recommendation_service
        self.execution_engine = execution_engine or ProjectExecutionEngine(
            history_file_path=self.recommendation_service.history_manager.history_file_path,
            require_trusted_callback=True,
        )
        self._previews: Dict[str, ExecutionPreview] = {}
        self._cancelled_ids: set[str] = set()

    def invalidate_all_previews(self) -> None:
        """Cancels outstanding previews when the active project changes."""
        for pid, prev in self._previews.items():
            if prev.status == ExecutionStatus.PREVIEW_CREATED:
                prev.status = ExecutionStatus.REJECTED
                self._cancelled_ids.add(pid)

    def create_preview(
        self,
        user_request: str,
        project_path: Optional[Union[str, Path]] = None,
        selected_command_index: int = 0,
        timeout_seconds: Optional[int] = None,
    ) -> Tuple[bool, Optional[ExecutionPreview], Optional[str]]:
        ok, rec, err = self.recommendation_service.recommend(
            user_request=user_request,
            project_path=project_path,
        )
        if not ok or rec is None:
            return False, None, err

        preview = self.execution_engine.prepare_execution(
            recommendation=rec,
            authorized_project_root=Path(rec.project_root),
            selected_command_index=selected_command_index,
            timeout_seconds=timeout_seconds,
        )
        self._previews[preview.preview_id] = preview
        return True, preview, None

    def get_preview(self, preview_id: str) -> Optional[ExecutionPreview]:
        preview = self._previews.get(preview_id)
        if preview is None:
            return None
        # Reflect expiration dynamically
        if preview_id in self._cancelled_ids:
            preview.status = ExecutionStatus.REJECTED
        else:
            try:
                if datetime.now() > datetime.fromisoformat(preview.expires_at):
                    if preview.status == ExecutionStatus.PREVIEW_CREATED:
                        preview.status = ExecutionStatus.REJECTED
                        preview.warnings = list(preview.warnings) + ["Preview has expired."]
            except Exception:
                pass
        return preview

    def cancel_preview(self, preview_id: str) -> Tuple[bool, Optional[ExecutionPreview], Optional[str]]:
        preview = self._previews.get(preview_id)
        if preview is None:
            return False, None, f"Preview '{preview_id}' not found."
        self._cancelled_ids.add(preview_id)
        preview.status = ExecutionStatus.REJECTED
        if "Cancelled via API." not in preview.warnings:
            preview.warnings.append("Cancelled via API.")
        return True, preview, None
