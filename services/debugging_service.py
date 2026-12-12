"""Debugging & Error Diagnosis Service (Phase 17)."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import config
from core.debugging_engine import (
    DebuggingEngine,
    DebuggingReport,
    DebuggingRequest,
)
from services.project_service import ProjectService
from utils.history import HistoryManager


class DebuggingService:
    """Service wrapper around Phase 17 DebuggingEngine."""

    def __init__(
        self,
        project_service: ProjectService,
        debugging_engine: Optional[DebuggingEngine] = None,
        history_manager: Optional[HistoryManager] = None,
    ) -> None:
        self.project_service = project_service
        self.debugging_engine = debugging_engine or DebuggingEngine()
        self.history_manager = history_manager or HistoryManager(config.COMMAND_HISTORY_PATH)
        self._reports: Dict[str, DebuggingReport] = {}

    def analyze(
        self,
        error_text: str,
        project_path: Optional[Union[str, Path]] = None,
        command_context: Optional[str] = None,
    ) -> Tuple[bool, Optional[DebuggingReport], Optional[str]]:
        detection_result = None
        analysis_result = None
        resolved_root: Optional[str] = None

        if project_path is not None:
            ok, resolved, err = self.project_service.context.validate_directory(project_path)
            if not ok or resolved is None:
                return False, None, err
            detection_result = self.project_service.context.detector.detect(resolved)
            analysis_result = self.project_service.context.analyzer.analyze(resolved)
            resolved_root = str(resolved)
        else:
            curr = self.project_service.get_current()
            if curr["has_active_project"]:
                detection_result = curr["detection_result"]
                analysis_result = curr["analysis_result"]
                resolved_root = curr["project_root"]

        req = DebuggingRequest(
            error_text=error_text,
            project_root=resolved_root,
            command_context=command_context,
        )
        report = self.debugging_engine.diagnose(
            request=req,
            detection_result=detection_result,
            analysis_result=analysis_result,
        )
        self._reports[report.diagnostic_id] = report

        # Log sanitized debugging summary (distinct from execution records)
        self.history_manager.log_entry({
            "entry_type": "DEBUG_DIAGNOSIS",
            "diagnostic_id": report.diagnostic_id,
            "project_root": report.project_root,
            "project_name": report.project_name,
            "ecosystem": report.classification.ecosystem,
            "category": report.classification.category,
            "error_type": report.classification.error_type,
            "confidence": report.classification.confidence,
            "status": "DIAGNOSED",
            "timestamp": datetime.now().isoformat(),
        })
        return True, report, None

    def get_report(self, diagnostic_id: str) -> Optional[DebuggingReport]:
        return self._reports.get(diagnostic_id)

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        records = [
            r for r in self.history_manager.get_history()
            if r.get("entry_type") == "DEBUG_DIAGNOSIS"
        ]
        sliced = records[-limit:] if limit > 0 else records
        return list(reversed(sliced))
