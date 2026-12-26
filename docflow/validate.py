"""Business rules that decide auto-approve vs. human review. Cheap, deterministic, and explainable to an auditor."""

from __future__ import annotations

from decimal import Decimal

from .schemas import Extraction, Issue, parse_amount, printed_amounts


def _close(a: Decimal, b: Decimal, tol: float) -> bool:
    return abs(a - b) <= max(Decimal("1"), abs(b) * Decimal(str(tol)))


def validate(ex: Extraction, tolerance: float = 0.005, text: str | None = None) -> Extraction:
    """`text` is the document text the extraction came from. Leave it out after a human correction, which may rightly
    differ from what OCR read."""
    r = ex.receipt
    issues: list[Issue] = []
    total, subtotal, cash, change = (r.amount(f) for f in ("total", "subtotal", "cash", "change"))
    tax, service, discount = (r.amount(f) or Decimal(0) for f in ("tax", "service_charge", "discount"))

    if total is None:
        issues.append(Issue(code="missing_total", message="No grand total found."))
    elif total <= 0:
        issues.append(Issue(code="non_positive_total", message=f"Total {total} is not positive."))
    elif text is not None and abs(total) not in printed_amounts(text):
        # A model can return a total that OCR misread or lost. It is often right, but nothing on the page confirms it.
        issues.append(Issue(code="total_not_in_text", message=f"Total {total} does not appear in the document text."))

    for field in ("total", "subtotal", "tax", "cash", "change"):
        raw = getattr(r, field)
        if raw is not None and parse_amount(raw) is None:
            issues.append(Issue(code=f"unparseable_{field}", message=f"Could not read {field} '{raw}' as an amount."))

    priced = [parse_amount(i.price) for i in r.items]
    if r.items and subtotal is not None and all(p is not None for p in priced):
        if not _close(sum(priced, Decimal(0)), subtotal, tolerance):
            issues.append(
                Issue(code="items_vs_subtotal", message=f"Line items sum to {sum(priced, Decimal(0))}, subtotal says {subtotal}.")
            )

    if r.items and subtotal is None and total is not None and total > 0 and all(p is not None for p in priced):
        # Without a subtotal, the line items are the only cross-check: a total below what was bought is a misread
        # (an item count, a tax line or a subtotal mistaken for the total), so it must not be auto-approved.
        items_sum = sum(priced, Decimal(0))
        if items_sum - abs(discount) > total and not _close(items_sum - abs(discount), total, tolerance):
            issues.append(
                Issue(code="items_exceed_total", message=f"Line items sum to {items_sum}, more than the total {total}.")
            )

    if total is not None and subtotal is not None:
        # Tax may be printed as included or added; accept either reading.
        candidates = [subtotal + tax + service - abs(discount), subtotal + service - abs(discount), subtotal - abs(discount)]
        if not any(_close(c, total, tolerance) for c in candidates):
            issues.append(
                Issue(
                    code="subtotal_vs_total",
                    message=f"Subtotal {subtotal} (+tax {tax}, service {service}, "
                    f"discount {discount}) does not reconcile with total {total}.",
                )
            )

    if total is not None and cash is not None and change is not None and not _close(cash - change, total, tolerance):
        issues.append(Issue(code="cash_vs_change", message=f"Cash {cash} - change {change} != total {total}."))

    if not r.items:
        issues.append(Issue(code="no_items", message="No line items found.", severity="warning"))

    ex.issues = issues
    return ex
