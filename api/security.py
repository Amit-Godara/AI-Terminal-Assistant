"""Security middleware and local session validation for Phase 15 FastAPI service."""

import secrets
from typing import Optional, Set

from fastapi import Header, HTTPException, Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

ALLOWED_LOCAL_HOSTS: Set[str] = {"127.0.0.1", "localhost", "::1"}
ALLOWED_HOST_HEADERS: Set[str] = {"127.0.0.1", "localhost", "testserver", "[::1]"}
MAX_REQUEST_BODY_BYTES = 1024 * 1024  # 1 MB


def validate_bind_host(host: str) -> str:
    """Enforces local-only binding (127.0.0.1 / localhost / ::1)."""
    normalized = (host or "").strip().lower()
    if normalized not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Security: Refusing to bind API to non-localhost address '{host}'. "
            "Only 127.0.0.1, localhost, or ::1 are permitted."
        )
    return normalized


class LocalSecurityMiddleware(BaseHTTPMiddleware):
    """Enforces Host header validation and request body size limits."""

    def __init__(self, app, max_body_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        super().__init__(app)
        self.max_body_bytes = max_body_bytes

    async def dispatch(self, request: Request, call_next):
        # 1. Host header validation (mitigates DNS rebinding)
        host_header = (request.headers.get("host") or "").split(":")[0].strip().lower()
        if host_header and host_header not in ALLOWED_HOST_HEADERS:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": f"Forbidden Host header: '{host_header}'. Localhost only."},
            )

        # 2. Request size limit check
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_body_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Request payload exceeds maximum allowed size."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header."},
                )

        body = await request.body()
        if len(body) > self.max_body_bytes:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": "Request payload exceeds maximum allowed size."},
            )

        return await call_next(request)


def generate_session_token() -> str:
    """Generates a cryptographically random local session token."""
    return secrets.token_urlsafe(32)


def verify_session_token_dep(expected_token: Optional[str]):
    """Builds a FastAPI dependency that validates X-Session-Token or Bearer token."""

    async def _verify(
        x_session_token: Optional[str] = Header(default=None),
        authorization: Optional[str] = Header(default=None),
    ) -> None:
        if expected_token is None:
            return
        provided = x_session_token
        if not provided and authorization and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()

        if not provided or not secrets.compare_digest(provided, expected_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing local session token.",
            )

    return _verify
