"""VisionInspect AI — Async Unit-of-Work Transaction Coordinator."""

from __future__ import annotations

from typing import Any, Callable, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from src.database.exceptions import TransactionError
from src.database.repositories import (
    ArtifactMetadataRepository,
    InspectionRepository,
    ModelExecutionRepository,
    QCDecisionRepository,
    UserRepository,
    UserSessionRepository,
)


class AsyncUnitOfWork:
    """Request-scoped async transaction boundary owning a single AsyncSession.

    Guarantees explicit commit/rollback semantics without leaking sessions across
    requests or permitting nested ambiguous re-entry.
    """

    def __init__(self, session_factory: Callable[[], Any]) -> None:
        self._session_factory = session_factory
        self._session: Optional[AsyncSession] = None
        self._committed: bool = False
        self._rolled_back: bool = False

        self.inspections: InspectionRepository
        self.model_executions: ModelExecutionRepository
        self.qc_decisions: QCDecisionRepository
        self.artifacts: ArtifactMetadataRepository
        self.users: UserRepository
        self.user_sessions: UserSessionRepository

    async def __aenter__(self) -> AsyncUnitOfWork:
        if self._session is not None:
            raise TransactionError("AsyncUnitOfWork does not support nested re-entry.")

        self._session = self._session_factory()
        self._committed = False
        self._rolled_back = False

        self.inspections = InspectionRepository(self._session)
        self.model_executions = ModelExecutionRepository(self._session)
        self.qc_decisions = QCDecisionRepository(self._session)
        self.artifacts = ArtifactMetadataRepository(self._session)
        self.users = UserRepository(self._session)
        self.user_sessions = UserSessionRepository(self._session)
        return self

    @property
    def session(self) -> AsyncSession:
        if self._session is None:
            raise TransactionError("Cannot access session on an inactive AsyncUnitOfWork.")
        return self._session

    async def commit(self) -> None:
        if self._session is None:
            raise TransactionError("Cannot commit an inactive AsyncUnitOfWork.")
        if self._rolled_back:
            raise TransactionError("Cannot commit an already rolled-back transaction.")
        if not self._committed:
            await self._session.commit()
            self._committed = True

    async def rollback(self) -> None:
        if self._session is None:
            raise TransactionError("Cannot rollback an inactive AsyncUnitOfWork.")
        if not self._rolled_back:
            await self._session.rollback()
            self._rolled_back = True

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._session is None:
            return
        try:
            if exc_type is not None:
                await self.rollback()
            elif not self._committed and not self._rolled_back:
                await self.commit()
        finally:
            session = self._session
            self._session = None
            await session.close()
