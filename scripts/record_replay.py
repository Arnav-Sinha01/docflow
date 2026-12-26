"""Record a review session from a running DocFlow service, for the replay page in docs/.

    python scripts/record_replay.py upload 001 008 009 ...        # send CORD test photos to the service
    python scripts/record_replay.py review cord-009.png approve --note "..."
    python scripts/record_replay.py review cord-014.png correct total=52000
    python scripts/record_replay.py export                        # write docs/replay/session.json and the photos
    python scripts/record_replay.py pages                         # copy the review screen into docs/ (also run by export)

Everything in the replay comes from the service's own API answers; this script adds only the photo paths.
The photos are from the CORD-v2 test split (Park et al. 2019, CC BY 4.0), prepared by evals/prepare_cord.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CORD = ROOT / ".cache" / "cord" / "test"
WEB = ROOT / "docflow" / "web"
DOCS = ROOT / "docs"
OUT = DOCS / "replay"
REVIEWER = "Arnav"


def client(api: str) -> httpx.Client:
    return httpx.Client(base_url=api, timeout=600)


def find(c: httpx.Client, filename: str) -> dict:
    for d in c.get("/v1/documents", params={"limit": 100}).json():
        if d["filename"] == filename:
            return d
    sys.exit(f"no document named {filename}")


def upload(c: httpx.Client, ids: list[str]) -> None:
    for i in ids:
        path = CORD / f"{i}.png"
        r = c.post("/v1/documents", files={"file": (f"cord-{i}.png", path.read_bytes(), "image/png")}, data={"source": "upload"})
        r.raise_for_status()
        d = c.get(f"/v1/documents/{r.json()['id']}").json()
        errors = [x["code"] for x in d["issues_detail"] if x["severity"] == "error"]
        print(f"cord-{i}: {d['status']:<13} {d['extractor']:<10} total={d['total']} {d['latency_ms'] / 1000:.1f}s {errors}")


def review(c: httpx.Client, filename: str, action: str, fields: list[str], note: str | None) -> None:
    d = find(c, filename)
    corrections = {k: (v or None) for k, v in (f.split("=", 1) for f in fields)} or None
    r = c.post(
        f"/v1/documents/{d['id']}/review", json={"action": action, "reviewer": REVIEWER, "corrections": corrections, "note": note}
    )
    print(r.status_code, r.json().get("status", r.json()))


def export(c: httpx.Client) -> None:
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    docs = []
    for s in c.get("/v1/documents", params={"limit": 100}).json():
        d = c.get(f"/v1/documents/{s['id']}").json()
        name = Path(d["filename"]).stem + ".jpg"
        im = Image.open(CORD / (Path(d["filename"]).stem.removeprefix("cord-") + ".png")).convert("RGB")
        im.thumbnail((900, 1400), Image.LANCZOS)
        im.save(OUT / "img" / name, "JPEG", quality=72, optimize=True, progressive=True)
        d["file"] = f"replay/img/{name}"
        docs.append(d)
    docs.sort(key=lambda d: d["created_at"])
    reviewed = sum(1 for d in docs if d["history"])
    flagged = reviewed + sum(1 for d in docs if d["status"] == "needs_review")
    session = {
        "recorded": {
            "date": date.today().isoformat(),
            "what": (
                f"{len(docs)} receipt photos from the CORD-v2 test set (CC BY 4.0). Each was read by OCR, then by the rules, "
                "the fine-tuned 0.5B model and Qwen2.5-3B in turn, stopping at the first record that passed every check. "
                f"{flagged} never passed and went to the review queue; {reviewed} were reviewed for this recording and the rest are left for you. "
                "The dataset blurs shop names, so the merchant field often holds the first readable line instead."
            ),
        },
        "documents": docs,
    }
    (OUT / "session.json").write_text(json.dumps(session, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(docs)} documents, {reviewed} reviewed")
    pages()


def pages() -> None:
    """docs/ is the same screen the service serves, pointed at the recorded session. tests/test_web.py checks they match."""
    (DOCS / "web").mkdir(parents=True, exist_ok=True)
    for name in ("app.js", "app.css"):
        (DOCS / "web" / name).write_bytes((WEB / name).read_bytes())
    html = (WEB / "index.html").read_text(encoding="utf-8")
    html = html.replace(
        "<title>DocFlow · review</title>",
        "<title>DocFlow · review (replay)</title>\n"
        '<meta name="description" content="DocFlow\'s review screen, replaying a recorded session on receipt photos.">',
    )
    html = html.replace(
        '<script src="web/app.js"></script>',
        '<script>window.DOCFLOW_REPLAY = "replay/session.json";</script>\n<script src="web/app.js"></script>',
    )
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://127.0.0.1:8078")
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload")
    up.add_argument("ids", nargs="+")
    rv = sub.add_parser("review")
    rv.add_argument("filename")
    rv.add_argument("action", choices=["approve", "reject", "correct"])
    rv.add_argument("fields", nargs="*", help="field=value, for correct")
    rv.add_argument("--note")
    sub.add_parser("export")
    sub.add_parser("pages")
    a = ap.parse_args()
    with client(a.api) as c:
        if a.cmd == "pages":
            pages()
        elif a.cmd == "upload":
            upload(c, a.ids)
        elif a.cmd == "review":
            review(c, a.filename, a.action, a.fields, a.note)
        else:
            export(c)


if __name__ == "__main__":
    main()
