"""Find CORD train receipts that repeat a validation or test receipt, so they can be left out of fine-tuning.

    python -m finetune.overlap --train F:/mission-ml/data/cord/train --out F:/mission-ml/data/cord/train_excluded.json

CORD's splits have different ids but not always different receipts: some texts appear in more than one split. A train
receipt is excluded when, compared with any validation or test receipt, it has the same text, the same items and total,
or a text similarity of at least 85 (rapidfuzz ratio). The last rule also catches different purchases from the same shop.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent.parent
SIMILARITY = 85


def squash(text: object) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().upper()


def signature(gold: dict) -> tuple | None:
    """Items and total as printed. None when either is missing, because two empty labels are not a match."""
    if not gold["items"] or not gold["total"]:
        return None
    return tuple(sorted((squash(i["name"]), squash(i["price"])) for i in gold["items"])), squash(gold["total"])


def load(folder: Path) -> dict[str, tuple[str, tuple | None]]:
    out = {}
    for path in sorted(folder.glob("*.gold.json")):
        rid = path.name.removesuffix(".gold.json")
        text = (folder / f"{rid}.goldocr.txt").read_text(encoding="utf-8")
        out[rid] = (squash(text), signature(json.loads(path.read_text(encoding="utf-8"))))
    return out


def match(a: tuple[str, tuple | None], b: tuple[str, tuple | None]) -> tuple[str, float] | None:
    score = fuzz.ratio(a[0], b[0])
    if a[0] == b[0]:
        return "same_text", score
    if a[1] is not None and a[1] == b[1]:
        return "same_items_and_total", score
    if score >= SIMILARITY:
        return "similar_text", score
    return None


def find_overlap(train: dict, held_out: dict[str, dict]) -> tuple[dict[str, list[dict]], dict[str, list[str]]]:
    """Returns the excluded train ids with their matches, and per held-out split the ids with no match in train."""
    excluded: dict[str, list[dict]] = {}
    unmatched: dict[str, list[str]] = {}
    for split, receipts in held_out.items():
        unmatched[split] = []
        for rid, receipt in receipts.items():
            hits = [(tid, found) for tid, t in train.items() if (found := match(receipt, t))]
            for tid, (reason, score) in hits:
                excluded.setdefault(tid, []).append({"split": split, "id": rid, "reason": reason, "score": round(score, 1)})
            if not hits:
                unmatched[split].append(rid)
    return dict(sorted(excluded.items())), unmatched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--held-out", type=Path, default=ROOT / ".cache" / "cord", help="folder with validation/ and test/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect", type=int, default=800, help="stop if the train folder is incomplete")
    args = ap.parse_args()

    train = load(args.train)
    if len(train) != args.expect:
        raise SystemExit(f"expected {args.expect} train receipts in {args.train}, found {len(train)}")
    held_out = {split: load(args.held_out / split) for split in ("validation", "test")}
    for split, receipts in held_out.items():
        if not receipts:
            raise SystemExit(f"no {split} receipts in {args.held_out / split}; run evals.prepare_cord first")

    excluded, unmatched = find_overlap(train, held_out)
    rows = [
        {
            "id": int(tid),
            "reason": ", ".join(sorted({h["reason"] for h in hits})),
            "match": ", ".join(f"{h['split']}/{h['id']}" for h in hits),
            "score": max(h["score"] for h in hits),
        }
        for tid, hits in excluded.items()
    ]
    result = {
        "similarity_threshold": SIMILARITY,
        "train_total": len(train),
        "train_kept": len(train) - len(excluded),
        "excluded": rows,
        "test_no_train_match": [int(i) for i in unmatched["test"]],
        "validation_no_train_match": [int(i) for i in unmatched["validation"]],
    }
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"excluded {len(excluded)} of {len(train)} train receipts, {len(train) - len(excluded)} left")
    for split, receipts in held_out.items():
        print(f"{split}: {len(receipts) - len(unmatched[split])} of {len(receipts)} have a match in train")


if __name__ == "__main__":
    main()
