"""Execution preview and status routes (Phase 15).

STRICT SECURITY POLICY:
- No endpoint accepts `approved: true` or executes commands over HTTP.
- HTTP clients may only request previews, inspect preview status, or cancel previews.
"""

from fastapi import APIRouter, HTTPException, Request, status

from api.schemas.models import (
    ExecutionPreviewRequest,
    ExecutionPreviewResponse,
)


def _to_preview_response(preview) -> ExecutionPreviewResponse:
    return ExecutionPreviewResponse(
        preview_id=preview.preview_id,
        preview_hash=preview.preview_hash,
        created_at=preview.created_at,
        expires_at=preview.expires_at,
        user_request=preview.user_request,
        project_name=preview.project_name,
        authorized_project_root=preview.authorized_project_root,
        command=preview.command,
        executable=preview.executable,
        arguments=preview.arguments,
        working_directory=preview.working_directory,
        evidence_source=preview.evidence_source,
        evidence_category=preview.evidence_category.value,
        risk_level=preview.risk_level.value,
        expected_operation=preview.expected_operation,
        executes_project_code=preview.executes_project_code,
        warnings=preview.warnings,
        timeout_seconds=preview.timeout_seconds,
        approval_required=True,
        http_approval_supported=False,
        status=preview.status.value,
        is_blocked=preview.is_blocked,
        block_reason=preview.block_reason,
    )


def create_execution_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/execution", tags=["Execution"])

    @router.post("/preview", response_model=ExecutionPreviewResponse)
    async def create_execution_preview(payload: ExecutionPreviewRequest, request: Request):
        exec_service = request.app.state.execution_service
        ok, preview, err = exec_service.create_preview(
            user_request=payload.user_request,
            project_path=payload.project_path,
            selected_command_index=payload.selected_command_index,
            timeout_seconds=payload.timeout_seconds,
        )
        if not ok or preview is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err or "Failed to prepare execution preview.")
        return _to_preview_response(preview)

    @router.get("/{preview_id}", response_model=ExecutionPreviewResponse)
    async def get_execution_preview(preview_id: str, request: Request):
        exec_service = request.app.state.execution_service
        preview = exec_service.get_preview(preview_id)
        if preview is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Preview '{preview_id}' not found.")
        return _to_preview_response(preview)

    @router.post("/{preview_id}/cancel", response_model=ExecutionPreviewResponse)
    async def cancel_execution_preview(preview_id: str, request: Request):
        exec_service = request.app.state.execution_service
        ok, preview, err = exec_service.cancel_preview(preview_id)
        if not ok or preview is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=err or f"Preview '{preview_id}' not found.")
        return _to_preview_response(preview)

    return router
