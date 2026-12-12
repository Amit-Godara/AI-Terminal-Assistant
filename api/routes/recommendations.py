"""Command discovery recommendation routes (Phase 15)."""

import shlex
from fastapi import APIRouter, HTTPException, Request, status

from api.schemas.models import (
    RecommendationRequest,
    RecommendationResponse,
    RecommendationItemResponse,
)
from core.project_command_engine import CommandRiskLevel


def _extract_args(cmd_text: str) -> list[str]:
    try:
        tokens = shlex.split(cmd_text, posix=False)
        return [t.strip('"').strip("'") for t in tokens[1:]] if len(tokens) > 1 else []
    except Exception:
        parts = cmd_text.split()
        return parts[1:] if len(parts) > 1 else []


def create_recommendations_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/recommendations", tags=["Recommendations"])

    @router.post("", response_model=RecommendationResponse)
    async def get_recommendations(payload: RecommendationRequest, request: Request):
        rec_service = request.app.state.recommendation_service
        ok, rec, err = rec_service.recommend(
            user_request=payload.user_request,
            project_path=payload.project_path,
            target_os=payload.target_os,
            target_shell=payload.target_shell,
        )
        if not ok or rec is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err or "Recommendation failed.")

        rec_items = [
            RecommendationItemResponse(
                command=c.command,
                arguments=_extract_args(c.command),
                working_directory=c.working_directory,
                explanation=c.explanation,
                evidence_source=c.evidence_source,
                evidence_category=c.evidence_category.value,
                confidence=c.confidence,
                risk_level=c.risk_level.value,
                warnings=c.warnings,
            )
            for c in rec.recommended_commands
        ]
        alt_items = [
            RecommendationItemResponse(
                command=c.command,
                arguments=_extract_args(c.command),
                working_directory=c.working_directory,
                explanation=c.explanation,
                evidence_source=c.evidence_source,
                evidence_category=c.evidence_category.value,
                confidence=c.confidence,
                risk_level=c.risk_level.value,
                warnings=c.warnings,
            )
            for c in rec.alternative_commands
        ]
        eligible = bool(rec.recommended_commands) and not rec.requires_clarification and rec.risk_level != CommandRiskLevel.HIGH

        return RecommendationResponse(
            user_request=rec.user_request,
            detected_task=rec.detected_task.value,
            project_name=rec.project_name,
            project_root=rec.project_root,
            recommended_commands=rec_items,
            alternative_commands=alt_items,
            explanations=rec.explanations,
            evidence_sources=rec.evidence_sources,
            confidence=rec.confidence,
            requires_clarification=rec.requires_clarification,
            clarification_question=rec.clarification_question,
            risk_level=rec.risk_level.value,
            extracted_entities=rec.extracted_entities,
            target_os=rec.target_os,
            target_shell=rec.target_shell,
            execution_eligible=eligible,
            execution_allowed=False,
            warnings=rec.warnings,
        )

    return router
