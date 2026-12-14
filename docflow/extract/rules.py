"""Keyword + regex baseline. No model, deterministic, about 1 ms per receipt: the bar the LLM has to beat."""

from __future__ import annotations

import re
import time

from ..schemas import Extraction, LineItem, Receipt

AMOUNT = r"-?\(?(?:rp\.?|rs\.?|inr|idr|\$|₹)?\s*(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)\)?(?!\d)"
_AMOUNT_RE = re.compile(AMOUNT, re.I)

COUNT = "_count"  # pseudo-field: the line is claimed, its number is never stored

# Checked in order; the first keyword that matches a line claims it. English + Indonesian + Indian receipt vocabulary.
KEYWORDS: list[tuple[str, re.Pattern]] = [
    # "Total Item: 3", "Total Qty 5", "Total 7 item": counts, not money. Claimed first so "total" never sees them.
    (COUNT, re.compile(r"\btotal\s*(?:items?|qty|quantity|pcs)\b|\btotal\s+\d+\s+items?\b", re.I)),
    ("subtotal", re.compile(r"\bsub[\s.,-]*total\b|\bsubttl\b|\bjumlah\b|\bitem\s*total\b", re.I)),
    ("change", re.compile(r"\bchange\b|\bkembali(an)?\b|\bchg\b", re.I)),
    ("cash", re.compile(r"\bcash\b|\btunai\b|\bpaid\b|\bbayar\b", re.I)),
    ("tax", re.compile(r"\btax\b|\bpb\s*-?\s*1|\bppn\b|\bgst\b|\bvat\b|\bpajak\b|\bcgst\b|\bsgst\b", re.I)),
    ("service_charge", re.compile(r"\bservice\b|\bsvc\b|\bsc\b", re.I)),
    ("discount", re.compile(r"\bdisc(ount)?\b|\bdiskon\b|\bpotongan\b", re.I)),
    # "TL", "DUE"/"DU", "Amount:" and "Netto" are cash-register abbreviations for the grand total.
    ("total", re.compile(r"\btotal\b|\bamount\s*due\b|\bnet\s*amount\b|\bdue?\b|\btl\b|\bamount\b|\bnetto\b", re.I)),
]
_ITEM_RE = re.compile(rf"^(?:(?P<qty>\d+(?:[.,]\d+)?)\s*[xX]?\s+)?(?P<name>.*?[A-Za-z].*?)\s+(?P<price>{AMOUNT})\s*$", re.I)
_DATE_RE = re.compile(r"\b(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\.?\s+\d{2,4})\b")
_NUMBER_RE = re.compile(
    r"\b(?:invoice|inv|bill|receipt|nota|struk|no\.?\s*nota|trx)\s*(?:no\.?|number|#)?\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]{2,})", re.I
)
_SKIP_ITEM = re.compile(r"\b(total|qty|items?|tel|phone|date|time|table|kasir|cashier|npwp|no\.?|bill|receipt|invoice)\b", re.I)


def last_amount(line: str) -> str | None:
    found = [m.group(0).strip() for m in _AMOUNT_RE.finditer(line) if re.search(r"\d", m.group(0))]
    return found[-1] if found else None


class RuleExtractor:
    name = "rules"

    def extract(self, text: str) -> Extraction:
        started = time.perf_counter()
        fields: dict[str, str] = {}
        items: list[LineItem] = []
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        first_money_line = None
        for i, line in enumerate(lines):
            for field, pattern in KEYWORDS:
                if pattern.search(line):
                    amount = last_amount(line) or (last_amount(lines[i + 1]) if i + 1 < len(lines) else None)
                    negative = amount is not None and amount.lstrip().startswith(("-", "("))
                    if field == "total" and negative:  # a per-item discount line, never the grand total
                        amount = None
                    if amount and field != COUNT and field not in fields:
                        fields[field] = amount
                    first_money_line = first_money_line if first_money_line is not None else i
                    break
        # Items: priced lines before the first totals line.
        for line in lines[: first_money_line if first_money_line is not None else len(lines)]:
            m = _ITEM_RE.match(line)
            if m and not _SKIP_ITEM.search(m.group("name")):
                items.append(
                    LineItem(name=m.group("name").strip(" .:-"), quantity=m.group("qty"), price=m.group("price").strip())
                )
        date = next((m.group(1) for ln in lines if (m := _DATE_RE.search(ln))), None)
        number = next((m.group(1) for ln in lines if (m := _NUMBER_RE.search(ln))), None)
        receipt = Receipt(merchant=lines[0] if lines else None, date=date, invoice_number=number, items=items, **fields)
        return Extraction(receipt=receipt, extractor=self.name, latency_ms=(time.perf_counter() - started) * 1000)
