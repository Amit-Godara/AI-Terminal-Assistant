"""Sanitized audit history routes (Phase 15)."""

from fastapi import APIRouter, HTTPException, Query, Request, status

from api.schemas.models import HistoryListResponse


def create_history_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/history", tags=["History"])

    @router.get("", response_model=HistoryListResponse)
    async def list_history(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
    ):
        history_service = request.app.state.history_service
        records = history_service.list_history(limit=limit)
        return HistoryListResponse(count=len(records), records=records)

    @router.get("/{execution_id}")
    async def get_history_entry(execution_id: str, request: Request):
        history_service = request.app.state.history_service
        record = history_service.get_by_execution_id(execution_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"History record '{execution_id}' not found.",
            )
        return record

    return router
