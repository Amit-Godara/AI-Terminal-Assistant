"""Debugging & Error Diagnosis FastAPI routes (Phase 17).

Analysis-only: never modifies source code or executes commands.
"""

from fastapi import APIRouter, HTTPException, Query, Request, status

from api.schemas.models import DebuggingAnalyzeRequest, HistoryListResponse


def create_debugging_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/debugging", tags=["Debugging"])

    @router.post("/analyze")
    async def analyze_error(payload: DebuggingAnalyzeRequest, request: Request):
        debugging_service = request.app.state.debugging_service
        ok, report, err = debugging_service.analyze(
            error_text=payload.error_text,
            project_path=payload.project_path,
            command_context=payload.command_context,
        )
        if not ok or report is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err or "Debugging analysis failed.")
        return report.model_dump()

    @router.get("/history", response_model=HistoryListResponse)
    async def debugging_history(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
    ):
        debugging_service = request.app.state.debugging_service
        records = debugging_service.get_history(limit=limit)
        return HistoryListResponse(count=len(records), records=records)

    @router.get("/{diagnostic_id}")
    async def get_diagnostic_report(diagnostic_id: str, request: Request):
        debugging_service = request.app.state.debugging_service
        report = debugging_service.get_report(diagnostic_id)
        if report is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Diagnostic report '{diagnostic_id}' not found.",
            )
        return report.model_dump()

    return router
