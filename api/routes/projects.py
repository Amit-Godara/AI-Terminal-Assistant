"""Project detection, analysis, and context routes (Phase 15)."""

from fastapi import APIRouter, HTTPException, Request, status

from api.schemas.models import ProjectPathRequest


def create_projects_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/projects", tags=["Projects"])

    @router.post("/detect")
    async def detect_project(payload: ProjectPathRequest, request: Request):
        project_service = request.app.state.project_service
        ok, result, err = project_service.detect(payload.project_path)
        if not ok or result is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err or "Invalid project path.")
        return result.model_dump()

    @router.post("/analyze")
    async def analyze_project(payload: ProjectPathRequest, request: Request):
        project_service = request.app.state.project_service
        ok, result, err = project_service.analyze(payload.project_path)
        if not ok or result is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err or "Invalid project path.")
        return result.model_dump()

    @router.get("/current")
    async def get_current_project(request: Request):
        project_service = request.app.state.project_service
        curr = project_service.get_current()
        det = curr["detection_result"].model_dump() if curr["detection_result"] else None
        ana = curr["analysis_result"].model_dump() if curr["analysis_result"] else None
        return {
            "has_active_project": curr["has_active_project"],
            "project_root": curr["project_root"],
            "project_name": curr["project_name"],
            "detection_result": det,
            "analysis_result": ana,
        }

    @router.post("/switch")
    async def switch_project(payload: ProjectPathRequest, request: Request):
        project_service = request.app.state.project_service
        ok, curr, err = project_service.switch_project(payload.project_path)
        if not ok:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err or "Failed to switch project.")
        return {
            "switched": True,
            "project_root": curr["project_root"],
            "project_name": curr["project_name"],
        }

    return router
