"""Request and response schemas with strict Pydantic validation (Phase 15)."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class StrictRequestModel(BaseModel):
    """Base request model forbidding unexpected fields (e.g., forged approved=true)."""
    model_config = ConfigDict(extra="forbid")


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "AI Terminal Assistant Local API"
    version: str = "2.0.0"
    bind_scope: str = "127.0.0.1"
    execution_via_http_allowed: bool = False


class ProjectPathRequest(StrictRequestModel):
    project_path: str = Field(..., min_length=1, max_length=512)


class RecommendationRequest(StrictRequestModel):
    user_request: str = Field(..., min_length=1, max_length=1000)
    project_path: Optional[str] = Field(default=None, max_length=512)
    target_os: Optional[str] = Field(default=None, max_length=32)
    target_shell: Optional[str] = Field(default=None, max_length=32)


class RecommendationItemResponse(BaseModel):
    command: str
    arguments: List[str] = Field(default_factory=list)
    working_directory: str
    explanation: str
    evidence_source: str
    evidence_category: str
    confidence: float
    risk_level: str
    warnings: List[str] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    user_request: str
    detected_task: str
    project_name: Optional[str] = None
    project_root: str
    recommended_commands: List[RecommendationItemResponse] = Field(default_factory=list)
    alternative_commands: List[RecommendationItemResponse] = Field(default_factory=list)
    explanations: List[str] = Field(default_factory=list)
    evidence_sources: List[str] = Field(default_factory=list)
    confidence: float
    requires_clarification: bool
    clarification_question: Optional[str] = None
    risk_level: str
    extracted_entities: Dict[str, Any] = Field(default_factory=dict)
    target_os: str = "Windows"
    target_shell: str = "powershell"
    execution_eligible: bool = False
    execution_allowed: bool = False
    warnings: List[str] = Field(default_factory=list)


class ExecutionPreviewRequest(StrictRequestModel):
    user_request: str = Field(..., min_length=1, max_length=1000)
    project_path: Optional[str] = Field(default=None, max_length=512)
    selected_command_index: int = Field(default=0, ge=0, le=20)
    timeout_seconds: Optional[int] = Field(default=None, ge=1, le=300)


class ExecutionPreviewResponse(BaseModel):
    preview_id: str
    preview_hash: str
    created_at: str
    expires_at: str
    user_request: str
    project_name: Optional[str] = None
    authorized_project_root: str
    command: str
    executable: str
    arguments: List[str] = Field(default_factory=list)
    working_directory: str
    evidence_source: str
    evidence_category: str
    risk_level: str
    expected_operation: str
    executes_project_code: bool
    warnings: List[str] = Field(default_factory=list)
    timeout_seconds: int
    approval_required: bool = True
    http_approval_supported: bool = False
    status: str
    is_blocked: bool
    block_reason: Optional[str] = None


class HistoryListResponse(BaseModel):
    count: int
    records: List[Dict[str, Any]] = Field(default_factory=list)


class DebuggingAnalyzeRequest(StrictRequestModel):
    error_text: str = Field(..., min_length=1, max_length=32768)
    project_path: Optional[str] = Field(default=None, max_length=512)
    command_context: Optional[str] = Field(default=None, max_length=512)
