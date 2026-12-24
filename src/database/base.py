"""VisionInspect AI — SQLAlchemy 2.0 Declarative Base & Common Types."""

from __future__ import annotations

import datetime
from typing import Any

from sqlalchemy import JSON, MetaData
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

JSONVariant = JSON().with_variant(postgresql.JSONB(astext_type=None), "postgresql")


def utc_now() -> datetime.datetime:
    """Returns timezone-aware current UTC timestamp."""
    return datetime.datetime.now(datetime.timezone.utc)


class Base(DeclarativeBase):
    """Base SQLAlchemy 2.0 ORM declarative class with deterministic naming conventions."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map: dict[Any, Any] = {}
