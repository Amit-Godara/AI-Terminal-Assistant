"""Local-only FastAPI application entry point (Phase 15)."""

import os
from pathlib import Path
from typing import Optional, Union

from fastapi import Depends, FastAPI
import uvicorn

import config
from api.routes.projects import create_projects_router
from api.routes.recommendations import create_recommendations_router
from api.routes.execution import create_execution_router
from api.routes.history import create_history_router
from api.routes.debugging import create_debugging_router
from api.schemas.models import HealthResponse
from api.security import (
    LocalSecurityMiddleware,
    generate_session_token,
    validate_bind_host,
    verify_session_token_dep,
)
from services.project_service import ProjectService
from services.recommendation_service import RecommendationService
from services.execution_service import ExecutionService
from services.history_service import HistoryService
from services.debugging_service import DebuggingService
from utils.history import HistoryManager


def create_app(
    history_file_path: Optional[Path] = None,
    session_token: Optional[str] = None,
    require_session_token: bool = True,
    initial_project_root: Optional[Union[str, Path]] = None,
) -> FastAPI:
    """Builds and configures the local-only FastAPI application."""
    app = FastAPI(
        title="AI Terminal Assistant Local API",
        description=(
            "Local-only REST API exposing project detection, intelligence, "
            "command discovery, execution previews, and sanitized audit history. "
            "HTTP-based command approval/execution is disabled by design."
        ),
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    effective_token = (
        session_token
        if session_token is not None
        else (generate_session_token() if require_session_token else None)
    )

    hist_path = history_file_path or config.COMMAND_HISTORY_PATH
    history_manager = HistoryManager(hist_path)

    project_service = ProjectService()
    recommendation_service = RecommendationService(
        project_service=project_service,
        history_manager=history_manager,
    )
    execution_service = ExecutionService(
        project_service=project_service,
        recommendation_service=recommendation_service,
    )
    # Invalidate pending execution previews whenever active project switches
    project_service._on_project_switched = execution_service.invalidate_all_previews

    if initial_project_root is not None:
        project_service.switch_project(initial_project_root)

    history_service = HistoryService(history_manager=history_manager)
    debugging_service = DebuggingService(
        project_service=project_service,
        history_manager=history_manager,
    )

    app.state.session_token = effective_token
    app.state.project_service = project_service
    app.state.recommendation_service = recommendation_service
    app.state.execution_service = execution_service
    app.state.history_service = history_service
    app.state.debugging_service = debugging_service

    app.add_middleware(LocalSecurityMiddleware)

    auth_deps = [Depends(verify_session_token_dep(effective_token))] if effective_token else []

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
    async def health_check():
        return HealthResponse()

    app.include_router(create_projects_router(), dependencies=auth_deps)
    app.include_router(create_recommendations_router(), dependencies=auth_deps)
    app.include_router(create_execution_router(), dependencies=auth_deps)
    app.include_router(create_history_router(), dependencies=auth_deps)
    app.include_router(create_debugging_router(), dependencies=auth_deps)

    return app


def run_api_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_project_root: Optional[Union[str, Path]] = None,
) -> None:
    """Starts Uvicorn bound strictly to localhost (127.0.0.1)."""
    validated_host = validate_bind_host(host)
    env_token = (os.environ.get("AI_TERMINAL_SESSION_TOKEN") or "").strip() or None
    app = create_app(
        session_token=env_token,
        initial_project_root=initial_project_root,
    )
    token = app.state.session_token
    print(f"AI Terminal Assistant Local API starting on http://{validated_host}:{port}", flush=True)
    print(f"OpenAPI Docs: http://{validated_host}:{port}/docs", flush=True)
    if env_token is None:
        print(f"Local Session Token (X-Session-Token): {token}", flush=True)
    uvicorn.run(
        app,
        host=validated_host,
        port=port,
        log_level="info",
        timeout_keep_alive=15,
    )
