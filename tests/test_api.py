import csv
import io
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from docflow import webhooks
from docflow.api import app
from docflow.samples import receipt_pdf


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def upload(client, data, name="r.pdf", **form):
    return client.post("/v1/documents", files={"file": (name, data, "application/pdf")}, data=form)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] is True and body["llm"] is False


def test_clean_receipt_is_auto_approved(client):
    resp = upload(client, receipt_pdf())
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "auto_approved" and body["total"] == "535.50" and body["date"] == "2025-03-07"
    assert body["merchant"] == "Blue Tokai Cafe"


def test_duplicate_upload_is_idempotent(client):
    first = upload(client, receipt_pdf()).json()
    again = upload(client, receipt_pdf())
    assert again.status_code == 200 and again.headers["x-docflow-duplicate"] == "true" and again.json()["id"] == first["id"]


def test_inconsistent_receipt_goes_to_review_then_gets_corrected(client):
    doc = upload(client, receipt_pdf(number="INV-2", mismatch=Decimal("40"))).json()
    assert doc["status"] == "needs_review" and "subtotal_vs_total" in doc["issues"]
    queue = client.get("/v1/review-queue").json()
    assert [d["id"] for d in queue] == [doc["id"]] and queue[0]["reasons"]

    fixed = client.post(
        f"/v1/documents/{doc['id']}/review", json={"action": "correct", "reviewer": "asha", "corrections": {"total": "535.50"}}
    )
    assert fixed.status_code == 200 and fixed.json()["status"] == "approved"
    details = client.get(f"/v1/documents/{doc['id']}").json()
    assert details["history"][0]["changes"]["total"] == {"from": "575.50", "to": "535.50"}
    assert client.get("/v1/review-queue").json() == []
    assert client.post(f"/v1/documents/{doc['id']}/review", json={"action": "approve", "reviewer": "asha"}).status_code == 409


def test_bad_correction_stays_in_review(client):
    doc = upload(client, receipt_pdf(number="INV-3", mismatch=Decimal("40"))).json()
    resp = client.post(
        f"/v1/documents/{doc['id']}/review", json={"action": "correct", "reviewer": "a", "corrections": {"tax": "1.00"}}
    )
    assert resp.json()["status"] == "needs_review"


def test_reject_and_errors(client):
    doc = upload(client, receipt_pdf(number="INV-4", mismatch=Decimal("9"))).json()
    assert (
        client.post(f"/v1/documents/{doc['id']}/review", json={"action": "reject", "reviewer": "a"}).json()["status"]
        == "rejected"
    )
    assert client.post("/v1/documents/nope/review", json={"action": "approve", "reviewer": "a"}).status_code == 404
    assert client.get("/v1/documents/nope").status_code == 404
    assert client.post(f"/v1/documents/{doc['id']}/review", json={"action": "delete", "reviewer": "a"}).status_code == 422


def test_upload_validation(client, monkeypatch):
    assert upload(client, b"plain text", name="notes.txt").status_code == 415
    assert upload(client, b"").status_code == 422
    monkeypatch.setenv("DOCFLOW_MAX_UPLOAD_MB", "0.0001")
    from docflow.config import get_settings

    get_settings.cache_clear()
    assert upload(client, receipt_pdf()).status_code == 413


def test_reports_and_export(client):
    upload(client, receipt_pdf())
    upload(
        client,
        receipt_pdf(merchant="Chai Point", number="INV-9", date="15/04/2025", items=[("Masala Chai", 4, Decimal("60.00"))]),
    )
    upload(client, receipt_pdf(merchant="Chai Point", number="INV-10", mismatch=Decimal("30")))  # needs review: excluded
    by_merchant = client.get("/v1/reports/spend").json()
    assert by_merchant == [
        {"merchant": "Blue Tokai Cafe", "documents": 1, "total": "535.50"},
        {"merchant": "Chai Point", "documents": 1, "total": "252.00"},
    ]
    by_month = client.get("/v1/reports/spend", params={"group_by": "month"}).json()
    assert {r["month"] for r in by_month} == {"2025-03", "2025-04"}
    stats = client.get("/v1/stats").json()
    assert stats["total"] == 3 and stats["auto_approved"] == 2 and stats["straight_through_rate"] == pytest.approx(0.667)
    rows = list(csv.reader(io.StringIO(client.get("/v1/export.csv").text)))
    assert rows[0][:3] == ["id", "status", "merchant"] and len(rows) == 4
    assert len(client.get("/v1/documents", params={"q": "chai"}).json()) == 2
    assert len(client.get("/v1/documents", params={"date_from": "2025-04-01"}).json()) == 1
    assert client.get("/v1/documents", params={"date_from": "April"}).status_code == 422


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("DOCFLOW_API_KEY", "s3cret")
    assert client.get("/v1/stats").status_code == 401
    assert client.get("/v1/stats", headers={"x-api-key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200  # health stays open for load balancers


def test_webhooks_are_signed(client, monkeypatch):
    sent = []

    class Ok:
        is_success = True
        status_code = 200

    monkeypatch.setattr(
        webhooks.httpx, "post", lambda url, content, headers, timeout: sent.append((url, content, headers)) or Ok()
    )
    monkeypatch.setenv("DOCFLOW_WEBHOOK_URL", "http://n8n.local/webhook/docflow")
    monkeypatch.setenv("DOCFLOW_WEBHOOK_SECRET", "k")
    from docflow.config import get_settings

    get_settings.cache_clear()
    upload(client, receipt_pdf(mismatch=Decimal("40")))
    url, body, headers = sent[0]
    assert headers["x-docflow-event"] == "document.needs_review"
    assert headers["x-docflow-signature"] == webhooks.sign(body, "k")


def test_webhook_failure_never_breaks_processing(monkeypatch):
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(webhooks.httpx, "post", boom)
    monkeypatch.setattr(webhooks.time, "sleep", lambda s: None)
    from docflow.config import Settings

    assert webhooks.emit("x", {}, Settings(webhook_url="http://x")) is False
