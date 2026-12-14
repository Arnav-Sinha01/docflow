"""Persistence: SQLAlchemy 2.0, runs on PostgreSQL in production and SQLite for local use and tests."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import date, datetime, timezone
from decimal import Decimal
from functools import lru_cache

from sqlalchemy import JSON, Date, DateTime, Float, ForeignKey, Index, Numeric, String, Text, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from .config import get_settings

JsonType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Status:
    AUTO_APPROVED = "auto_approved"
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    ALL = (AUTO_APPROVED, NEEDS_REVIEW, APPROVED, REJECTED)


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (Index("ix_documents_status_created", "status", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # idempotent uploads
    filename: Mapped[str] = mapped_column(String(255))
    size_bytes: Mapped[int]
    source: Mapped[str] = mapped_column(String(32), default="api")  # api | rpa | email | ...
    status: Mapped[str] = mapped_column(String(16), index=True)
    ocr_source: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text)
    extractor: Mapped[str] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(64))
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    merchant: Mapped[str | None] = mapped_column(String(255), index=True)
    doc_date: Mapped[date | None] = mapped_column(Date, index=True)
    currency: Mapped[str | None] = mapped_column(String(8))
    total: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    data: Mapped[dict] = mapped_column(JsonType)  # the full Receipt
    issues: Mapped[list] = mapped_column(JsonType, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    events: Mapped[list[ReviewEvent]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="ReviewEvent.created_at"
    )


class ReviewEvent(Base):
    """Append-only audit trail: who changed what, and when."""

    __tablename__ = "review_events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    action: Mapped[str] = mapped_column(String(16))  # approve | reject | correct
    reviewer: Mapped[str] = mapped_column(String(128))
    changes: Mapped[dict] = mapped_column(JsonType, default=dict)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    document: Mapped[Document] = relationship(back_populates="events")


@lru_cache
def get_engine(url: str | None = None) -> Engine:
    url = url or get_settings().database_url
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    return create_engine(url, **kwargs)


def init_db(engine: Engine | None = None) -> None:
    Base.metadata.create_all(engine or get_engine())


def session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=engine or get_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    with session_factory()() as session:
        yield session
