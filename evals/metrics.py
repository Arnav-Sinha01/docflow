"""Field-level and line-item scoring for receipt extraction."""

from __future__ import annotations

from rapidfuzz import fuzz

from docflow.schemas import parse_amount

FIELDS = ("total", "subtotal", "tax", "service_charge", "discount", "cash", "change")


def same_amount(pred, gold, field: str = "") -> bool:
    a, b = parse_amount(pred), parse_amount(gold)
    if a is None or b is None:
        return False
    return abs(a) == abs(b) if field == "discount" else a == b


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def field_counts(pred: dict, gold: dict) -> dict[str, tuple[int, int, int]]:
    """Per field: (tp, fp, fn). A wrong value counts as both a false positive and a false negative."""
    out = {}
    for f in FIELDS:
        g, p = gold.get(f), pred.get(f)
        g_ok, p_ok = parse_amount(g) is not None, parse_amount(p) is not None
        if g_ok and p_ok and same_amount(p, g, f):
            out[f] = (1, 0, 0)
        else:
            out[f] = (0, int(p_ok), int(g_ok))
    return out


def match_items(pred: list[dict], gold: list[dict], name_threshold: int = 70) -> tuple[int, int, int]:
    """Greedy one-to-one matching: same line price and a similar name (token-set ratio >= threshold)."""
    unused = list(range(len(gold)))
    tp = 0
    for p in pred:
        for j in unused:
            g = gold[j]
            if (
                same_amount(p.get("price"), g.get("price"))
                and fuzz.token_set_ratio(str(p.get("name", "")).upper(), str(g.get("name", "")).upper()) >= name_threshold
            ):
                tp += 1
                unused.remove(j)
                break
    return tp, len(pred) - tp, len(gold) - tp
