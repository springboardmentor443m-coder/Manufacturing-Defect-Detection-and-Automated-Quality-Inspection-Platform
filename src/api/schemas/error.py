"""VisionInspect AI — Structured API Error Response Schema."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict


class ErrorResponse(BaseModel):
    """Consistent error envelope returned across all VisionInspect AI API endpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error_code: str
    message: str
    request_id: str
    details: Optional[Dict[str, Any]] = None
