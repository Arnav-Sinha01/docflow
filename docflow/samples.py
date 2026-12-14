"""Generate realistic sample receipts as PDFs (text layer) or PNGs (pixels only, needs OCR). Used by tests and the RPA demo portal.
Merchants are fictional."""

from __future__ import annotations

import io
from decimal import Decimal


def _lines(
    merchant: str,
    items: list[tuple[str, int, Decimal]],
    date: str,
    number: str,
    tax_rate: Decimal,
    cash: Decimal | None,
    mismatch: Decimal,
) -> list[str]:
    subtotal = sum((q * p for _, q, p in items), Decimal(0))
    tax = (subtotal * tax_rate).quantize(Decimal("0.01"))
    total = subtotal + tax + mismatch
    out = [merchant, "12 Market Road, Pune", f"Invoice No: {number}", f"Date: {date}", ""]
    out += [f"{q} x {name}  {q * p:.2f}" for name, q, p in items]
    out += ["", f"Subtotal  {subtotal:.2f}", f"GST {tax_rate * 100:.0f}%  {tax:.2f}", f"TOTAL  {total:.2f}"]
    if cash is not None:
        out += [f"Cash  {cash:.2f}", f"Change  {cash - total:.2f}"]
    return out + ["Thank you!"]


def receipt_pdf(
    merchant: str = "Blue Tokai Cafe",
    items: list[tuple[str, int, Decimal]] | None = None,
    date: str = "07/03/2025",
    number: str = "INV-1001",
    tax_rate: Decimal = Decimal("0.05"),
    cash: Decimal | None = None,
    mismatch: Decimal = Decimal(0),
) -> bytes:
    """A one-page PDF receipt. `mismatch` adds an error to the printed total, to exercise the review queue."""
    import pymupdf

    items = items or [("Cold Brew", 2, Decimal("180.00")), ("Croissant", 1, Decimal("150.00"))]
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=420)
    y = 30
    for line in _lines(merchant, items, date, number, tax_rate, cash, mismatch):
        page.insert_text((20, y), line, fontsize=10, fontname="cour")
        y += 15
    doc.set_metadata({"title": f"Receipt {number}", "producer": "docflow.samples", "creationDate": "", "modDate": ""})
    data = doc.tobytes(no_new_id=True)  # byte-identical for identical inputs, so duplicate detection is testable
    doc.close()
    return data


def receipt_png(**kwargs) -> bytes:
    """The same receipt rendered to an image with no text layer, so it has to go through OCR."""
    import pymupdf

    with pymupdf.open(stream=receipt_pdf(**kwargs), filetype="pdf") as doc:
        return doc[0].get_pixmap(dpi=200).tobytes("png")


def to_bytes(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
