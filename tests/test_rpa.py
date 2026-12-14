"""End-to-end RPA run: a real headless browser against the mock portal, uploading into the DocFlow API."""

import os
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

pytest.importorskip("playwright")
CHANNEL = os.environ.get("RPA_BROWSER_CHANNEL")  # CI installs Chromium; locally set RPA_BROWSER_CHANNEL=msedge


@pytest.fixture(scope="module")
def portal_url():
    from rpa.portal import app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


def _browser_available() -> bool:
    from playwright.sync_api import Error, sync_playwright

    try:
        with sync_playwright() as pw:
            pw.chromium.launch(headless=True, channel=CHANNEL).close()
        return True
    except Error:
        return False


def test_bot_harvests_every_invoice_once(portal_url, tmp_path):
    if not _browser_available():
        pytest.skip("no headless browser installed (run `playwright install chromium`)")
    from docflow.api import app
    from rpa.bot import run
    from rpa.portal import INVOICES

    state = tmp_path / "state.json"
    with TestClient(app) as docflow:
        first = run(portal_url, docflow, state, "accounts", "demo-pass", channel=CHANNEL, artifacts=tmp_path)
        assert first.seen == len(INVOICES) == first.uploaded and not first.failed
        assert first.needs_review == 1 and first.auto_approved == len(INVOICES) - 1  # SUP-24034 has a bad total
        again = run(portal_url, docflow, state, "accounts", "demo-pass", channel=CHANNEL, artifacts=tmp_path)
        assert again.skipped_known == len(INVOICES) and again.uploaded == 0
        assert {d["source"] for d in docflow.get("/v1/documents", params={"limit": 50}).json()} == {"rpa"}


def test_bot_reports_bad_credentials(portal_url, tmp_path):
    if not _browser_available():
        pytest.skip("no headless browser installed")
    from rpa.bot import run

    with pytest.raises(RuntimeError, match="credentials"):
        run(portal_url, None, tmp_path / "s.json", "accounts", "wrong", channel=CHANNEL, artifacts=tmp_path)
    assert (tmp_path / "failure.png").exists()
