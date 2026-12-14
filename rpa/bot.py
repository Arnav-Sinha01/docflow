"""RPA bot: sign in to the supplier portal, walk every page of invoices, download the new ones and push them into DocFlow.

    python -m rpa.bot --portal http://127.0.0.1:8100 --docflow http://127.0.0.1:8000

Idempotent by design: a state file remembers processed invoice numbers, and DocFlow itself de-duplicates by content hash,
so a re-run after a crash picks up where it stopped. Runs headless; on any failure it saves a screenshot for debugging.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

logger = logging.getLogger("docflow.rpa")


@dataclass
class RunReport:
    seen: int = 0
    skipped_known: int = 0
    uploaded: int = 0
    duplicates: int = 0
    auto_approved: int = 0
    needs_review: int = 0
    failed: list[str] = field(default_factory=list)


def run(
    portal: str,
    uploader: httpx.Client,
    state_file: Path,
    user: str,
    password: str,
    channel: str | None = None,
    artifacts: Path = Path("rpa/artifacts"),
    max_retries: int = 2,
) -> RunReport:
    from playwright.sync_api import TimeoutError as PwTimeout
    from playwright.sync_api import sync_playwright

    done: set[str] = set(json.loads(state_file.read_text())) if state_file.exists() else set()
    report = RunReport()
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(headless=True, channel=channel)
        page = browser.new_context(accept_downloads=True).new_page()
        page.set_default_timeout(15_000)
        try:
            page.goto(portal)
            page.fill("#username", user)
            page.fill("#password", password)
            page.click("#sign-in")
            if page.locator("[role=alert]").count():
                raise RuntimeError("Portal rejected the credentials")
            while True:
                page.wait_for_selector("#invoices")
                for row in page.locator("tr[data-invoice]").all():
                    number = row.get_attribute("data-invoice")
                    report.seen += 1
                    if number in done:
                        report.skipped_known += 1
                        continue
                    for attempt in range(1, max_retries + 2):
                        try:
                            with page.expect_download() as dl:
                                row.locator("a.download").click()
                            path = Path(tmp) / f"{number}.pdf"
                            dl.value.save_as(path)
                            resp = uploader.post(
                                "/v1/documents",
                                files={"file": (path.name, path.read_bytes(), "application/pdf")},
                                data={"source": "rpa"},
                            )
                            resp.raise_for_status()
                            body = resp.json()
                            report.uploaded += resp.status_code == 201
                            report.duplicates += resp.status_code == 200
                            report.auto_approved += body["status"] == "auto_approved"
                            report.needs_review += body["status"] == "needs_review"
                            done.add(number)
                            state_file.write_text(json.dumps(sorted(done)))
                            logger.info("%s -> %s (%s)", number, body["status"], body["id"])
                            break
                        except (PwTimeout, httpx.HTTPError) as exc:
                            logger.warning("%s attempt %d failed: %s", number, attempt, exc)
                            if attempt > max_retries:
                                report.failed.append(number)
                nxt = page.locator("#next")
                if not nxt.count():
                    break
                nxt.click()
        except Exception:
            artifacts.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(artifacts / "failure.png"), full_page=True)
            raise
        finally:
            browser.close()
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--portal", default="http://127.0.0.1:8100")
    ap.add_argument("--docflow", default="http://127.0.0.1:8000")
    ap.add_argument("--state", default="rpa/state.json")
    ap.add_argument(
        "--channel", default=os.environ.get("RPA_BROWSER_CHANNEL"), help="e.g. msedge or chrome; default: bundled Chromium"
    )
    args = ap.parse_args()
    headers = {"x-api-key": os.environ["DOCFLOW_API_KEY"]} if os.environ.get("DOCFLOW_API_KEY") else {}
    with httpx.Client(base_url=args.docflow, headers=headers, timeout=180) as client:
        report = run(
            args.portal,
            client,
            Path(args.state),
            os.environ.get("PORTAL_USER", "accounts"),
            os.environ.get("PORTAL_PASSWORD", "demo-pass"),
            channel=args.channel,
        )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
