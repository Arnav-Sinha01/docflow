"""Data contracts. Amounts stay as printed strings at the LLM boundary and become Decimals in one audited parser."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, Field

AMOUNT = r"-?\(?(?:rp\.?|rs\.?|inr|idr|\$|₹)?\s*(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)\)?(?!\d)"
AMOUNT_RE = re.compile(AMOUNT, re.I)


def parse_amount(raw: str | int | float | Decimal | None) -> Decimal | None:
    """Parse a printed amount into a Decimal.

    Rules, in order:
    * both '.' and ',' present: the right-most one is the decimal mark ('1,234.50', '1.234,50');
    * one kind, repeated: thousands separators ('1.234.567');
    * one kind, once: thousands if exactly three digits follow ('60.000', '1,234'), else decimal ('45.50', '12,5').
    Currency symbols and spaces are ignored; a leading '-' or surrounding parentheses mean negative.
    """
    if raw is None:
        return None
    if isinstance(raw, int | float | Decimal):
        return Decimal(str(raw))
    text = str(raw).strip()
    negative = text.startswith("-") or (text.startswith("(") and text.endswith(")"))
    s = re.sub(r"[^\d.,]", "", text).strip(".,")
    if not s:
        return None
    kinds = {c for c in s if c in ".,"}
    if len(kinds) == 2:
        mark = max(s.rfind("."), s.rfind(","))
        s = re.sub(r"[.,]", "", s[:mark]) + "." + s[mark + 1 :]
    elif len(kinds) == 1:
        sep = kinds.pop()
        head, _, tail = s.rpartition(sep)
        s = s.replace(sep, "") if s.count(sep) > 1 or len(tail) == 3 else head + "." + tail
    try:
        value = Decimal(s)
    except InvalidOperation:
        return None
    return -value if negative else value


def printed_amounts(text: str) -> set[Decimal]:
    """Every number in a document's text that reads as an amount, without its sign."""
    return {abs(v) for m in AMOUNT_RE.finditer(text) if (v := parse_amount(m.group(0))) is not None}


class LineItem(BaseModel):
    name: str
    quantity: str | None = Field(
        None, description="Quantity exactly as printed on that line (e.g. '2', '1X', 'x3'); null if none"
    )
    unit_price: str | None = Field(None, description="Unit price as printed, if shown")
    price: str | None = Field(None, description="Line total as printed")


class Receipt(BaseModel):
    """What the extractor must return. Every amount is the text exactly as printed; null when not on the document."""

    merchant: str | None = Field(None, description="Store or supplier name")
    date: str | None = Field(None, description="Transaction or invoice date as printed")
    invoice_number: str | None = Field(None, description="Receipt / invoice / bill number")
    currency: str | None = Field(None, description="ISO code or symbol if printed (e.g. IDR, INR, USD, Rp, $)")
    items: list[LineItem] = Field(default_factory=list)
    subtotal: str | None = Field(None, description="Subtotal before tax/service, as printed")
    discount: str | None = Field(None, description="Discount amount, as printed")
    service_charge: str | None = Field(None, description="Service charge, as printed")
    tax: str | None = Field(None, description="Tax amount (VAT, GST, PB1, PPN...), as printed, even if 0")
    total: str | None = Field(None, description="Grand total to pay")
    cash: str | None = Field(None, description="Cash tendered")
    change: str | None = Field(None, description="Change returned, as printed, even if 0")

    def amount(self, field: str) -> Decimal | None:
        return parse_amount(getattr(self, field))


AMOUNT_FIELDS = ("subtotal", "discount", "service_charge", "tax", "total", "cash", "change")


class Issue(BaseModel):
    code: str
    message: str
    severity: str = "error"  # error -> needs review; warning -> informational


class Extraction(BaseModel):
    receipt: Receipt
    extractor: str
    model: str | None = None
    attempts: int = 1
    latency_ms: float = 0.0
    issues: list[Issue] = Field(default_factory=list)
    stages_tried: list[str] = Field(default_factory=list, description="Models the cascade called for this document")

    @property
    def needs_review(self) -> bool:
        return any(i.severity == "error" for i in self.issues)
