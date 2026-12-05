"""VisionInspect AI — Async SQLAlchemy Engine & Session Lifecycle Manager."""

from __future__ import annotations

from typing import Optional

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.core.config import Settings, get_settings
from src.database.exceptions import (
    DatabaseDriverUnavailableError,
    DatabaseNotConfiguredError,
)


class DatabaseManager:
    """Explicit lifecycle manager for async SQLAlchemy engines and session factories.

    Does not create an engine or connect on import or instantiation unless `initialize()`
    is explicitly called, allowing offline metadata, ML, and config tests without a DB.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_settings()
        self._engine: Optional[AsyncEngine] = None
        self._session_factory: Optional[async_sessionmaker[AsyncSession]] = None

    @property
    def is_initialized(self) -> bool:
        return self._engine is not None and self._session_factory is not None

    def initialize(self) -> AsyncEngine:
        """Creates the AsyncEngine and async_sessionmaker lazily without logging secrets."""
        if self._engine is not None:
            return self._engine

        if self._settings.DATABASE_URL is None:
            raise DatabaseNotConfiguredError(
                "DATABASE_URL is not configured; cannot initialize PostgreSQL async engine."
            )

        dsn = self._settings.DATABASE_URL.get_secret_value()
        try:
            engine = create_async_engine(
                dsn,
                pool_size=self._settings.DB_POOL_SIZE,
                max_overflow=self._settings.DB_MAX_OVERFLOW,
                pool_timeout=self._settings.DB_POOL_TIMEOUT_SEC,
                pool_recycle=self._settings.DB_POOL_RECYCLE_SEC,
                pool_pre_ping=True,
                echo=self._settings.DB_ECHO,
            )
        except ModuleNotFoundError as exc:
            raise DatabaseDriverUnavailableError(
                f"Required async PostgreSQL driver is unavailable ({exc.name}). Install project requirements before connecting."
            ) from exc

        self._engine = engine
        self._session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        return self._engine

    @property
    def engine(self) -> AsyncEngine:
        return self.initialize()

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            self.initialize()
        assert self._session_factory is not None
        return self._session_factory

    async def dispose(self) -> None:
        """Disposes connection pool cleanly and resets internal engine references."""
        if self._engine is not None:
            engine = self._engine
            self._engine = None
            self._session_factory = None
            await engine.dispose()
