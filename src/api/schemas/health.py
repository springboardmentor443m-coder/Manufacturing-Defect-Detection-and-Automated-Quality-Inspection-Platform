"""VisionInspect AI — Liveness and Readiness Health Schemas."""

from __future__ import annotations

from typing import Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict


class LivenessResponse(BaseModel):
    """Process liveness response returned by GET /health."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ok"]
    service: str
    version: str


class WorkerPoolHealthSchema(BaseModel):
    """Non-sensitive inference pool saturation summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_workers: int
    max_workers: int
    in_flight_requests: int
    shutting_down: bool


class ReadinessDependenciesSchema(BaseModel):
    """Per-dependency readiness state without secrets, paths, or stack traces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    database: Literal["ok", "unavailable", "not_configured"]
    model_registry: Literal["ok", "degraded", "unavailable"]
    verified_categories: int
    registered_categories: int
    worker_pool: WorkerPoolHealthSchema


class ReadinessResponse(BaseModel):
    """Infrastructure readiness payload returned by GET /ready."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ready", "not_ready"]
    service: str
    protocol: str
    dependencies: ReadinessDependenciesSchema
    details: Optional[Dict[str, str]] = None
