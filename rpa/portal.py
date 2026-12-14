"""A mock supplier portal for the RPA demo: login form, paginated invoice table, PDF downloads. All data is fictional.

uvicorn rpa.portal:app --host 127.0.0.1 --port 8100        # demo login: accounts / demo-pass (override via env)
"""

from __future__ import annotations

import os
import secrets
from decimal import Decimal
from html import escape

from fastapi import Cookie, FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from docflow.samples import receipt_pdf

USER = os.environ.get("PORTAL_USER", "accounts")
PASSWORD = os.environ.get("PORTAL_PASSWORD", "demo-pass")
PAGE_SIZE = 3
D = Decimal

INVOICES = [  # number, merchant, date, items, mismatch (a non-zero mismatch makes a document DocFlow should flag)
    ("SUP-24031", "Sahyadri Stationers", "02/03/2025", [("A4 paper ream", 10, D("240.00")), ("Stapler", 2, D("185.00"))], D(0)),
    ("SUP-24032", "Deccan Office Supplies", "05/03/2025", [("Printer toner", 1, D("3150.00"))], D(0)),
    ("SUP-24033", "Konkan Couriers", "09/03/2025", [("Express parcel", 3, D("120.00"))], D(0)),
    ("SUP-24034", "Sahyadri Stationers", "14/03/2025", [("Whiteboard markers", 12, D("35.00"))], D("50.00")),
    (
        "SUP-24035",
        "Pune Pantry Services",
        "21/03/2025",
        [("Coffee beans 1kg", 2, D("890.00")), ("Milk 1L", 10, D("66.00"))],
        D(0),
    ),
    ("SUP-24036", "Deccan Office Supplies", "28/03/2025", [("USB keyboard", 4, D("749.00"))], D(0)),
    ("SUP-24037", "Konkan Couriers", "02/04/2025", [("Bulk dispatch", 1, D("1800.00"))], D(0)),
]
SESSIONS: set[str] = set()

app = FastAPI(title="Supplier portal (demo)", docs_url=None, redoc_url=None)

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:system-ui;margin:40px;max-width:760px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:left}}.btn{{padding:6px 12px}}</style></head><body>{body}</body></html>"""


def _authed(sid: str | None) -> None:
    if sid not in SESSIONS:
        raise HTTPException(401, "Not logged in")


@app.get("/", response_class=HTMLResponse)
def login_page(error: str | None = None) -> str:
    err = '<p role="alert" style="color:#b00">Invalid credentials</p>' if error else ""
    return PAGE.format(
        title="Supplier portal: sign in",
        body=f"""<h1>Supplier portal</h1>{err}
<form method="post" action="/login"><label>User <input name="username" id="username"></label>
<label>Password <input name="password" id="password" type="password"></label>
<button class="btn" id="sign-in" type="submit">Sign in</button></form>""",
    )


@app.post("/login")
def login(username: str = Form(...), password: str = Form(...)) -> Response:
    if not (secrets.compare_digest(username, USER) and secrets.compare_digest(password, PASSWORD)):
        return RedirectResponse("/?error=1", status_code=303)
    sid = secrets.token_urlsafe(16)
    SESSIONS.add(sid)
    resp = RedirectResponse("/invoices?page=1", status_code=303)
    resp.set_cookie("sid", sid, httponly=True, samesite="strict")
    return resp


@app.get("/invoices", response_class=HTMLResponse)
def invoices(page: int = 1, sid: str | None = Cookie(None)) -> str:
    _authed(sid)
    pages = (len(INVOICES) + PAGE_SIZE - 1) // PAGE_SIZE
    page = max(1, min(page, pages))
    rows = "".join(
        f'<tr data-invoice="{n}"><td>{n}</td><td>{escape(m)}</td><td>{d}</td>'
        f'<td><a class="download" href="/invoices/{n}.pdf">Download PDF</a></td></tr>'
        for n, m, d, _, _ in INVOICES[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
    )
    nxt = f'<a id="next" href="/invoices?page={page + 1}">Next page</a>' if page < pages else ""
    return PAGE.format(
        title="Invoices",
        body=f"""<h1>Invoices</h1><p>Page {page} of {pages}</p>
<table id="invoices"><tr><th>Number</th><th>Supplier</th><th>Date</th><th></th></tr>{rows}</table><p>{nxt}</p>""",
    )


@app.get("/invoices/{number}.pdf")
def download(number: str, sid: str | None = Cookie(None)) -> Response:
    _authed(sid)
    for n, merchant, date, items, mismatch in INVOICES:
        if n == number:
            pdf = receipt_pdf(merchant=merchant, items=items, date=date, number=n, tax_rate=D("0.18"), mismatch=mismatch)
            return Response(pdf, media_type="application/pdf", headers={"content-disposition": f'attachment; filename="{n}.pdf"'})
    raise HTTPException(404, "No such invoice")
