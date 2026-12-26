"""The processing pipeline and the review workflow. The API, the RPA bot and the agent all go through here."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import Settings, get_settings
from .dates import parse_date
from .db import Document, ReviewEvent, Status
from .extract import build_extractor
from .ocr import read_document
from .schemas import Extraction, Receipt
from .validate import validate
from .webhooks import emit

logger = logging.getLogger("docflow.service")


class NotFound(LookupError):
    pass


class InvalidTransition(ValueError):
    pass


def summary(doc: Document) -> dict:
    return {
        "id": doc.id,
        "filename": doc.filename,
        "status": doc.status,
        "merchant": doc.merchant,
        "date": doc.doc_date.isoformat() if doc.doc_date else None,
        "currency": doc.currency,
        "total": str(doc.total) if doc.total is not None else None,
        "source": doc.source,
        "issues": [i["code"] for i in doc.issues if i.get("severity") == "error"],
        "created_at": doc.created_at.isoformat(),
    }


def _apply(doc: Document, ex: Extraction) -> None:
    r = ex.receipt
    doc.data = r.model_dump()
    doc.issues = [i.model_dump() for i in ex.issues]
    doc.merchant = (r.merchant or "").strip()[:255] or None
    doc.doc_date = parse_date(r.date)
    doc.currency = (r.currency or "").strip()[:8] or None
    total = r.amount("total")
    doc.total = total if total is not None and abs(total) < 10**12 else None


def stored_file(storage_dir: str, digest: str, filename: str) -> Path:
    """Where an upload is kept: its SHA-256 plus the original extension, so the name can't be chosen by the client."""
    suffix = Path(filename).suffix.lower()
    return Path(storage_dir) / f"{digest}{suffix if suffix[1:].isalnum() and len(suffix) <= 6 else ''}"


def process_document(
    session: Session, data: bytes, filename: str, source: str = "api", settings: Settings | None = None, extractor=None
) -> tuple[Document, bool]:
    """OCR -> extract -> validate -> store. Returns (document, created). Re-uploading the same bytes is a no-op."""
    settings = settings or get_settings()
    digest = hashlib.sha256(data).hexdigest()
    existing = session.scalar(select(Document).where(Document.sha256 == digest))
    if existing:
        return existing, False

    ocr = read_document(data, filename)
    extractor = extractor or build_extractor(settings.extractor)
    ex = validate(extractor.extract(ocr.text), settings.amount_tolerance, ocr.text)
    doc = Document(
        sha256=digest,
        filename=filename[:255],
        size_bytes=len(data),
        source=source,
        ocr_source=ocr.source,
        text=ocr.text,
        extractor=ex.extractor,
        model=ex.model,
        latency_ms=ex.latency_ms,
        status=Status.NEEDS_REVIEW if ex.needs_review else Status.AUTO_APPROVED,
    )
    _apply(doc, ex)
    session.add(doc)
    session.commit()
    if settings.storage_dir:
        path = stored_file(settings.storage_dir, digest, filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    logger.info("document %s %s via %s in %.0f ms", doc.id, doc.status, doc.extractor, doc.latency_ms)
    emit("document.needs_review" if doc.status == Status.NEEDS_REVIEW else "document.auto_approved", summary(doc), settings)
    return doc, True


def get_document(session: Session, doc_id: str) -> Document:
    doc = session.get(Document, doc_id)
    if doc is None:
        raise NotFound(f"Document {doc_id} not found")
    return doc


def review(
    session: Session,
    doc_id: str,
    action: str,
    reviewer: str,
    corrections: dict | None = None,
    note: str | None = None,
    settings: Settings | None = None,
) -> Document:
    """approve | reject | correct. Corrections are validated against the schema and re-checked by the business rules."""
    settings = settings or get_settings()
    doc = get_document(session, doc_id)
    if doc.status in (Status.APPROVED, Status.REJECTED):
        raise InvalidTransition(f"Document is already {doc.status}")
    changes: dict = {}
    if action == "correct":
        if not corrections:
            raise InvalidTransition("A correction needs at least one field")
        before = Receipt.model_validate(doc.data)
        after = Receipt.model_validate(before.model_dump() | corrections)
        changes = {
            k: {"from": getattr(before, k), "to": getattr(after, k)}
            for k in corrections
            if getattr(before, k) != getattr(after, k)
        }
        ex = validate(Extraction(receipt=after, extractor=doc.extractor), settings.amount_tolerance)
        _apply(doc, ex)
        doc.status = Status.NEEDS_REVIEW if ex.needs_review else Status.APPROVED
    elif action == "approve":
        doc.status = Status.APPROVED
    elif action == "reject":
        doc.status = Status.REJECTED
    else:
        raise InvalidTransition(f"Unknown action '{action}'")
    session.add(ReviewEvent(document_id=doc.id, action=action, reviewer=reviewer, changes=changes, note=note))
    session.commit()
    emit(f"document.{doc.status}", summary(doc) | {"reviewer": reviewer}, settings)
    return doc
