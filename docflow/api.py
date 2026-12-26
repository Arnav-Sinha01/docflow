"""
DocFlow REST API.

    uvicorn docflow.api:app --host 127.0.0.1 --port 8000          # OpenAPI docs at /docs

Upload -> OCR -> extraction (rules / LLM / cascade) -> validation -> auto-approve or review queue -> webhooks.
Set DOCFLOW_API_KEY to require an `X-API-Key` header on every /v1 route.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from . import __version__, tools
from .config import get_settings
from .db import Document, get_engine, get_session, init_db
from .extract import LLMUnavailable
from .ocr import SUPPORTED, UnsupportedDocument
from .service import InvalidTransition, NotFound, process_document, review, stored_file, summary

logger = logging.getLogger("docflow.api")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="DocFlow",
    version=__version__,
    lifespan=lifespan,
    description="Intelligent document processing for receipts and invoices, with a human review queue.",
)


def require_api_key(request: Request) -> None:
    expected = os.environ.get("DOCFLOW_API_KEY")
    if expected and request.headers.get("x-api-key") != expected:
        raise HTTPException(401, "Missing or invalid X-API-Key")


v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


# ── Schemas ──────────────────────────────────────────────────────────────────

StatusName = Literal["auto_approved", "needs_review", "approved", "rejected"]


class DocumentSummary(BaseModel):
    id: str
    filename: str
    status: str
    merchant: str | None
    date: str | None
    currency: str | None
    total: str | None
    source: str
    issues: list[str]
    created_at: str


class ReviewRequest(BaseModel):
    action: Literal["approve", "reject", "correct"]
    reviewer: str = Field(..., min_length=1, max_length=128)
    corrections: dict | None = Field(None, examples=[{"total": "68.200", "merchant": "Kopi Kenangan"}])
    note: str | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


# ── Middleware ───────────────────────────────────────────────────────────────


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    response.headers["x-process-time-ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response


# ── Routes ───────────────────────────────────────────────────────────────────


@app.get("/health", tags=["ops"])
def health() -> dict:
    settings = get_settings()
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # pragma: no cover - reported, not raised
        db_ok = False
    try:
        llm_ok = httpx.get(f"{settings.ollama_url}/api/tags", timeout=2).is_success
    except httpx.HTTPError:
        llm_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "version": __version__,
        "database": db_ok,
        "llm": llm_ok,
        "extractor": settings.extractor,
        "model": settings.model,
    }


@v1.post("/documents", response_model=DocumentSummary, status_code=201, tags=["documents"])
async def upload(
    response: Response, file: UploadFile = File(...), source: str = Form("api"), session: Session = Depends(get_session)
) -> dict:
    settings = get_settings()
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb:g} MB")
    if not data:
        raise HTTPException(422, "Empty file")
    try:
        doc, created = await run_in_threadpool(process_document, session, data, file.filename or "upload", source[:32])
    except UnsupportedDocument as exc:
        raise HTTPException(415, f"{exc}") from exc
    except LLMUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    if not created:
        response.status_code = 200
        response.headers["x-docflow-duplicate"] = "true"
    return summary(doc)


@v1.get("/documents", response_model=list[DocumentSummary], tags=["documents"])
def list_documents(
    status: StatusName | None = None,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> list[dict]:
    try:
        return tools.search_documents(session, query=q, status=status, date_from=date_from, date_to=date_to, limit=limit)
    except ValueError as exc:
        raise HTTPException(422, f"Bad date: {exc}") from exc


@v1.get("/documents/{doc_id}", tags=["documents"])
def document(doc_id: str, session: Session = Depends(get_session)) -> dict:
    try:
        return tools.document_details(session, doc_id)
    except NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


MEDIA_TYPES = {
    ".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".tif": "image/tiff", ".tiff": "image/tiff", ".bmp": "image/bmp",
}  # fmt: skip


@v1.get("/documents/{doc_id}/file", tags=["documents"])
def document_file(doc_id: str, session: Session = Depends(get_session)) -> FileResponse:
    """The original upload, if DOCFLOW_STORAGE_DIR was set when it arrived."""
    doc = session.get(Document, doc_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    storage = get_settings().storage_dir
    path = stored_file(storage, doc.sha256, doc.filename) if storage else None
    if path is None or not path.is_file():
        raise HTTPException(404, "The original file is not stored. Set DOCFLOW_STORAGE_DIR to keep uploads.")
    # Only the formats DocFlow accepts are served, each with a fixed type, and the browser may not run anything in it.
    headers = {
        "x-content-type-options": "nosniff",
        "content-security-policy": "sandbox",
        "cache-control": "private, max-age=3600",
    }
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix, "application/octet-stream"), headers=headers)


@v1.post("/documents/{doc_id}/review", response_model=DocumentSummary, tags=["review"])
def review_document(doc_id: str, req: ReviewRequest, session: Session = Depends(get_session)) -> dict:
    try:
        return summary(review(session, doc_id, req.action, req.reviewer, req.corrections, req.note))
    except NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except InvalidTransition as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:  # pydantic validation of corrections
        raise HTTPException(422, str(exc)) from exc


@v1.get("/review-queue", tags=["review"])
def queue(limit: int = Query(20, ge=1, le=100), session: Session = Depends(get_session)) -> list[dict]:
    return tools.review_queue(session, limit)


@v1.get("/stats", tags=["reports"])
def stats(session: Session = Depends(get_session)) -> dict:
    return tools.queue_stats(session)


@v1.get("/reports/spend", tags=["reports"])
def spend(
    group_by: Literal["merchant", "month"] = "merchant",
    date_from: str | None = None,
    date_to: str | None = None,
    session: Session = Depends(get_session),
) -> list[dict]:
    return tools.spend_summary(session, group_by, date_from, date_to)


@v1.get("/export.csv", tags=["reports"])
def export_csv(status: StatusName | None = None, session: Session = Depends(get_session)):
    stmt = select(Document).order_by(Document.created_at)
    if status:
        stmt = stmt.where(Document.status == status)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "status", "merchant", "date", "currency", "total", "invoice_number", "filename", "created_at"])
    for d in session.scalars(stmt):
        writer.writerow(
            [
                d.id,
                d.status,
                d.merchant,
                d.doc_date,
                d.currency,
                d.total,
                d.data.get("invoice_number"),
                d.filename,
                d.created_at.isoformat(),
            ]
        )
    return StreamingResponse(
        iter([buf.getvalue()]), media_type="text/csv", headers={"content-disposition": "attachment; filename=docflow-export.csv"}
    )


@v1.post("/ask", tags=["agent"])
async def ask(req: AskRequest, session: Session = Depends(get_session)) -> dict:
    from .agent import ask as run_agent

    try:
        return await run_in_threadpool(run_agent, session, req.question)
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"Model server unavailable: {exc}") from exc


WEB = Path(__file__).parent / "web"


@app.get("/", include_in_schema=False)
def web_app() -> FileResponse:
    """The reviewer screen. It calls the /v1 API from the browser, with the API key the reviewer enters."""
    return FileResponse(WEB / "index.html", media_type="text/html")


@app.get("/web/{name}", include_in_schema=False)
def web_asset(name: Literal["app.js", "app.css"]) -> FileResponse:
    return FileResponse(WEB / name, media_type="text/javascript" if name.endswith(".js") else "text/css")


@app.get("/v1/formats", tags=["documents"])
def formats() -> list[str]:
    return sorted(SUPPORTED)


app.include_router(v1)
