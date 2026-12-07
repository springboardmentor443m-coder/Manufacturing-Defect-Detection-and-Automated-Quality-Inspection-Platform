"""VisionInspect AI — Request Correlation Middleware & Structured Logging Setup."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import time
import uuid
from typing import Any, Callable, MutableMapping, Optional

from starlette.types import ASGIApp, Message, Receive, Scope, Send

_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar(
    "visioninspect_request_id", default="-"
)
_VALID_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._\-]{8,64}$")

REQUEST_ID_HEADER = "X-Request-ID"


def get_request_id() -> str:
    """Returns current request correlation ID from contextvars."""
    return _REQUEST_ID_CTX.get()


def sanitize_or_generate_request_id(candidate: Optional[str]) -> str:
    """Propagates a syntactically valid client request ID or generates a fresh UUIDv4."""
    if isinstance(candidate, str):
        cleaned = candidate.strip()
        if _VALID_REQUEST_ID_RE.match(cleaned):
            return cleaned
    return str(uuid.uuid4())


class RequestIdLogFilter(logging.Filter):
    """Attaches active request_id to log records without mutating sensitive payloads."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Minimal structured JSON log formatter safe for container stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", get_request_id()),
            "message": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=True)


def configure_api_logging(level: str = "INFO") -> None:
    """Configures centralized structured logging idempotently for visioninspect loggers."""
    root_logger = logging.getLogger("visioninspect")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.addFilter(RequestIdLogFilter())
        handler.setFormatter(StructuredJsonFormatter())
        root_logger.addHandler(handler)
    root_logger.propagate = False


class RequestCorrelationMiddleware:
    """Pure ASGI middleware propagating/generating X-Request-ID and timing HTTP calls."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._logger = logging.getLogger("visioninspect.api.http")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        inbound_id: Optional[str] = None
        for k, v in scope.get("headers", []):
            if k.lower() == b"x-request-id":
                inbound_id = v.decode("latin-1", errors="ignore")
                break

        request_id = sanitize_or_generate_request_id(inbound_id)
        scope.setdefault("state", {})["request_id"] = request_id
        token = _REQUEST_ID_CTX.set(request_id)

        t0 = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                raw_headers: list[tuple[bytes, bytes]] = list(message.get("headers", []))
                filtered = [
                    (hk, hv) for hk, hv in raw_headers if hk.lower() != b"x-request-id"
                ]
                filtered.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = filtered
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            route = scope.get("route")
            route_path = getattr(route, "path", scope.get("path", "-"))
            self._logger.info(
                "http_request method=%s route=%s status=%d latency_ms=%.2f",
                scope.get("method", "-"),
                route_path,
                status_code,
                latency_ms,
            )
            _REQUEST_ID_CTX.reset(token)
