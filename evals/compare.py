"""Paired bootstrap between two eval runs on the same receipts: is a difference bigger than the noise of n=100?

    python -m evals.compare evals/results/gold_cascade.json evals/results/gold_cascade-ft_....json

Both runs are re-scored per receipt from their saved predictions against the gold labels, then receipts are
resampled with replacement (the same draw for both runs) to get a 95% interval for each difference.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .metrics import field_counts, match_items, prf, same_amount

ROOT = Path(__file__).resolve().parent.parent


def per_doc(result: dict, split: str) -> dict[int, dict]:
    data = ROOT / ".cache" / "cord" / split
    out = {}
    for d in result["per_doc"]:
        gold = json.loads((data / f"{d['id']:03d}.gold.json").read_text(encoding="utf-8"))
        pred = d["pred"]
        fc = field_counts(pred, gold)
        out[d["id"]] = {
            "total": int(same_amount(pred.get("total"), gold.get("total"))),
            "auto": int(d["auto_approved"]),
            "auto_right": int(d["auto_approved"] and same_amount(pred.get("total"), gold.get("total"))),
            "fields": [sum(c[k] for c in fc.values()) for k in range(3)],
            "items": list(match_items(pred.get("items") or [], gold["items"])),
        }
    return out


def metrics(docs: list[dict]) -> dict:
    n = len(docs)
    f = [sum(d["fields"][k] for d in docs) for k in range(3)]
    it = [sum(d["items"][k] for d in docs) for k in range(3)]
    return {
        "total_accuracy": sum(d["total"] for d in docs) / n,
        "field_f1": prf(*f)["f1"],
        "item_f1": prf(*it)["f1"],
        "auto_approved": sum(d["auto"] for d in docs) / n,
        "auto_and_right": sum(d["auto_right"] for d in docs) / n,
        "auto_but_wrong": sum(d["auto"] - d["auto_right"] for d in docs) / n,
    }


def compare(a: dict, b: dict, split: str = "test", draws: int = 10000, seed: int = 7, only: set[int] | None = None) -> dict:
    da, db = per_doc(a, split), per_doc(b, split)
    if set(da) != set(db):
        raise ValueError("runs cover different receipts")
    ids = sorted(i for i in da if only is None or i in only)
    base_a, base_b = metrics([da[i] for i in ids]), metrics([db[i] for i in ids])
    rng = random.Random(seed)
    diffs: dict[str, list[float]] = {k: [] for k in base_a}
    for _ in range(draws):
        sample = [rng.choice(ids) for _ in ids]
        ma, mb = metrics([da[i] for i in sample]), metrics([db[i] for i in sample])
        for k in diffs:
            diffs[k].append(mb[k] - ma[k])
    out = {}
    for k, v in diffs.items():
        v.sort()
        out[k] = {
            "a": base_a[k],
            "b": base_b[k],
            "diff": base_b[k] - base_a[k],
            "ci95": [v[int(0.025 * draws)], v[int(0.975 * draws) - 1]],
        }
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ids-from", type=Path, help="JSON file with a list of receipt ids (or a dict holding one)")
    ap.add_argument("--key", default="test_no_train_match", help="which list to use when --ids-from holds a dict")
    args = ap.parse_args()
    only = None
    if args.ids_from:
        raw = json.loads(args.ids_from.read_text(encoding="utf-8"))
        only = {int(i) for i in (raw[args.key] if isinstance(raw, dict) else raw)}
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in (args.a, args.b)]
    res = compare(*runs, split=args.split, only=only)
    subset = f", {len(only)} receipts from {args.ids_from.name}:{args.key}" if only else ""
    print(f"A = {args.a.name}   B = {args.b.name}   (B - A, 95% paired bootstrap{subset})")
    for k, r in res.items():
        lo, hi = r["ci95"]
        print(f"  {k:16s} {r['a']:.3f} -> {r['b']:.3f}   {r['diff']:+.3f}  [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
