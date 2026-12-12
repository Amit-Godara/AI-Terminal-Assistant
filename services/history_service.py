"""Sanitized audit history service (Phase 15)."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from utils.history import HistoryManager

_SENSITIVE_KEYS = {
    "approval_token",
    "auth_secret",
    "hmac",
    "secret",
    "password",
    "api_key",
    "token",
    "credential",
    "private_key",
}


class HistoryService:
    """Provides read-only, sanitized access to HistoryManager audit records."""

    def __init__(self, history_manager: Optional[HistoryManager] = None) -> None:
        self.history_manager = history_manager or HistoryManager(config.COMMAND_HISTORY_PATH)

    def sanitize_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        cleaned: Dict[str, Any] = {}
        for k, v in record.items():
            k_lower = str(k).lower()
            if any(sk in k_lower for sk in _SENSITIVE_KEYS):
                continue
            cleaned[k] = v
        return cleaned

    def list_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        records = self.history_manager.get_history()
        sliced = records[-limit:] if limit > 0 else records
        return [self.sanitize_record(r) for r in reversed(sliced)]

    def get_by_execution_id(self, execution_id: str) -> Optional[Dict[str, Any]]:
        for r in self.history_manager.get_history():
            if r.get("execution_id") == execution_id or r.get("audit_id") == execution_id:
                return self.sanitize_record(r)
        return None
