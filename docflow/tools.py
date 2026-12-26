"""Read and write operations over the document store, written once and exposed three ways:
REST (api.py), MCP tools (mcp_server.py) and local-LLM function calling (agent.py).
Every function takes a Session and returns plain JSON-able data."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from .db import Document, Status
from .service import get_document, review, summary

APPROVED = (Status.APPROVED, Status.AUTO_APPROVED)


def search_documents(
    session: Session,
    query: str | None = None,
    status: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Find documents by merchant or text, status, and document date range (YYYY-MM-DD)."""
    stmt = select(Document).order_by(Document.created_at.desc()).limit(max(1, min(limit, 100)))
    if query:
        like = f"%{query.lower()}%"
        stmt = stmt.where(or_(func.lower(Document.merchant).like(like), func.lower(Document.text).like(like)))
    if status:
        stmt = stmt.where(Document.status == status)
    if date_from:
        stmt = stmt.where(Document.doc_date >= date.fromisoformat(date_from))
    if date_to:
        stmt = stmt.where(Document.doc_date <= date.fromisoformat(date_to))
    return [summary(d) for d in session.scalars(stmt)]


def document_details(session: Session, document_id: str) -> dict:
    """Everything known about one document: extracted fields, validation issues and review history."""
    doc = get_document(session, document_id)
    return summary(doc) | {
        "extractor": doc.extractor,
        "model": doc.model,
        "latency_ms": round(doc.latency_ms or 0.0, 1),
        "fields": doc.data,
        "issues_detail": doc.issues,
        "history": [
            {"action": e.action, "reviewer": e.reviewer, "changes": e.changes, "note": e.note, "at": e.created_at.isoformat()}
            for e in doc.events
        ],
        "text": doc.text,
    }


def review_queue(session: Session, limit: int = 20) -> list[dict]:
    """Documents waiting for a human, oldest first, with the reasons they were flagged."""
    stmt = (
        select(Document)
        .where(Document.status == Status.NEEDS_REVIEW)
        .order_by(Document.created_at.asc())
        .limit(max(1, min(limit, 100)))
    )
    return [
        summary(d) | {"reasons": [i["message"] for i in d.issues if i.get("severity") == "error"]} for d in session.scalars(stmt)
    ]


def spend_summary(
    session: Session, group_by: str = "merchant", date_from: str | None = None, date_to: str | None = None
) -> list[dict]:
    """Total approved spend and document count grouped by 'merchant' or 'month' (document date)."""
    if group_by == "month":
        bind = session.get_bind().dialect.name
        key = (
            func.to_char(Document.doc_date, "YYYY-MM") if bind == "postgresql" else func.strftime("%Y-%m", Document.doc_date)
        ).label("key")
    elif group_by == "merchant":
        key = func.coalesce(Document.merchant, "(unknown)").label("key")
    else:
        raise ValueError("group_by must be 'merchant' or 'month'")
    stmt = (
        select(key, func.count(Document.id), func.sum(Document.total))
        .where(Document.status.in_(APPROVED), Document.total.is_not(None))
        .group_by(key)
        .order_by(func.sum(Document.total).desc())
    )
    if date_from:
        stmt = stmt.where(Document.doc_date >= date.fromisoformat(date_from))
    if date_to:
        stmt = stmt.where(Document.doc_date <= date.fromisoformat(date_to))
    return [
        {group_by: k, "documents": n, "total": str(Decimal(t).quantize(Decimal("0.01")))} for k, n, t in session.execute(stmt)
    ]


def queue_stats(session: Session) -> dict:
    """How many documents are in each status."""
    rows = session.execute(select(Document.status, func.count(Document.id)).group_by(Document.status))
    counts = {s: 0 for s in Status.ALL} | dict(rows.all())
    total = sum(counts.values())
    return counts | {"total": total, "straight_through_rate": round(counts[Status.AUTO_APPROVED] / total, 3) if total else None}


def approve_document(session: Session, document_id: str, reviewer: str, note: str | None = None) -> dict:
    """Approve a document that is waiting for review."""
    return summary(review(session, document_id, "approve", reviewer=reviewer, note=note))
