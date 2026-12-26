"""The reviewer screen and the original-file endpoint."""

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docflow import api
from docflow.config import get_settings
from docflow.samples import receipt_png


@pytest.fixture
def client():
    with TestClient(api.app) as c:
        yield c


def test_the_reviewer_screen_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert 'src="web/app.js"' in page.text
    assert client.get("/web/app.js").status_code == 200
    assert client.get("/web/app.css").status_code == 200
    assert client.get("/web/other.js").status_code == 422  # only the two assets, never an arbitrary path


def test_the_original_is_kept_and_served_only_when_storage_is_on(client, tmp_path, monkeypatch):
    data = receipt_png()
    files = tmp_path / "files"
    monkeypatch.setenv("DOCFLOW_STORAGE_DIR", str(files))
    get_settings.cache_clear()
    try:
        doc = client.post("/v1/documents", files={"file": ("../../evil name.png", data, "image/png")}).json()
        got = client.get(f"/v1/documents/{doc['id']}/file")
        assert got.status_code == 200 and got.content == data
        assert got.headers["content-type"] == "image/png"
        assert got.headers["content-security-policy"] == "sandbox"
        # named by content, never by the client's filename
        assert [p.name for p in files.iterdir()] == [f"{hashlib.sha256(data).hexdigest()}.png"]
    finally:
        monkeypatch.delenv("DOCFLOW_STORAGE_DIR")
        get_settings.cache_clear()
    assert client.get(f"/v1/documents/{doc['id']}/file").status_code == 404
    assert client.get("/v1/documents/no-such-id/file").status_code == 404


def test_details_carry_what_the_screen_shows(client):
    """The detail pane prints the text the extractor read and how long it took, so the API must return both."""
    doc = client.post("/v1/documents", files={"file": ("r.png", receipt_png(), "image/png")}).json()
    got = client.get(f"/v1/documents/{doc['id']}").json()
    assert isinstance(got["text"], str) and got["text"].strip()
    assert isinstance(got["latency_ms"], float) and got["latency_ms"] >= 0


def test_the_public_replay_page_uses_the_same_screen():
    """docs/ is generated from docflow/web by scripts/record_replay.py; a stale copy would demo old code."""
    root = Path(__file__).resolve().parent.parent
    for name in ("app.js", "app.css"):
        assert (root / "docs" / "web" / name).read_bytes() == (root / "docflow" / "web" / name).read_bytes(), name
    page = (root / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'window.DOCFLOW_REPLAY = "replay/session.json"' in page
    session = json.loads((root / "docs" / "replay" / "session.json").read_text(encoding="utf-8"))
    for d in session["documents"]:
        assert (root / "docs" / d["file"]).is_file()
        assert {"text", "fields", "issues_detail", "history", "status"} <= d.keys()
