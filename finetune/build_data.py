"""Build the chat-format training and dev files for the fine-tuned extractor.

    python -m finetune.build_data --train-dir F:/mission-ml/data/cord/train --out F:/mission-ml/data/ft

Each receipt gives two examples: the dataset's own OCR text and RapidOCR text from the photo, so the model learns
to read noisy OCR too. Train receipts that duplicate or nearly duplicate a validation or test receipt are dropped
(see finetune/overlap.py); the list of dropped ids is read from <train-dir>/../train_excluded.json.
Runs in the DocFlow environment (it needs RapidOCR); training itself runs in a separate GPU environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docflow.extract.finetuned import AMOUNT_KEYS, SYSTEM, target_json, user_message
from docflow.schemas import AMOUNT_RE, parse_amount

ROOT = Path(__file__).resolve().parent.parent


def rapidocr_text(folder: Path, i: int) -> str:
    cached = folder / f"{i:03d}.rapidocr.txt"
    if not cached.exists():
        from docflow.ocr import ocr_image

        cached.write_text(ocr_image((folder / f"{i:03d}.png").read_bytes()).text, encoding="utf-8")
    return cached.read_text(encoding="utf-8")


def signed_amounts(text: str) -> set:
    return {v for m in AMOUNT_RE.finditer(text) if (v := parse_amount(m.group(0))) is not None}


def ocr_target(gold: dict, text: str, mode: str, stats: dict) -> dict | None:
    """The gold labels come from the original receipt, so OCR may have lost or misread a labelled amount.
    keep: train on the gold value anyway (the model learns to repair OCR); null: set amounts that aren't in the text
    to null (the model learns to copy only what it can see); drop: skip receipts with any such amount."""
    seen = signed_amounts(text)
    gold = json.loads(json.dumps(gold))
    missing = 0
    for k in AMOUNT_KEYS:
        v = parse_amount(gold.get(k))
        if v is not None and abs(v) not in {abs(x) for x in seen}:
            missing += 1
            if mode == "null":
                gold[k] = None
    for item in gold.get("items") or []:
        v = parse_amount(item.get("price"))
        if v is not None and v not in seen:
            missing += 1
            if mode == "null":
                item["price"] = None
    stats["amounts_missing"] = stats.get("amounts_missing", 0) + missing
    stats["receipts_with_missing"] = stats.get("receipts_with_missing", 0) + bool(missing)
    return None if mode == "drop" and missing else gold


def examples(
    folder: Path, ids: list[int], sources: tuple[str, ...], ocr_mode: str = "keep", stats: dict | None = None
) -> list[dict]:
    out = []
    stats = {} if stats is None else stats
    for n, i in enumerate(ids, 1):
        gold = json.loads((folder / f"{i:03d}.gold.json").read_text(encoding="utf-8"))
        for source in sources:
            text = (folder / f"{i:03d}.goldocr.txt").read_text(encoding="utf-8") if source == "gold" else rapidocr_text(folder, i)
            if source == "rapidocr" and len(text.strip()) < 20:
                stats["empty_ocr"] = stats.get("empty_ocr", 0) + 1  # OCR read nothing: no input to learn from
                continue
            labels = gold if source == "gold" else ocr_target(gold, text, ocr_mode, stats)
            if labels is None:
                continue
            target = target_json(labels)
            out.append(
                {
                    "id": i,
                    "source": source,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user_message(text)},
                        {"role": "assistant", "content": target},
                    ],
                }
            )
        if n % 50 == 0:
            print(f"  {folder.name}: {n}/{len(ids)}", flush=True)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, default=ROOT / ".cache" / "cord" / "validation")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", default="gold,rapidocr")
    ap.add_argument("--ocr-targets", choices=["keep", "null", "drop"], default="keep", help="see ocr_target()")
    args = ap.parse_args()
    sources = tuple(args.sources.split(","))

    excluded_file = args.train_dir.parent / "train_excluded.json"
    if not excluded_file.exists():
        sys.exit(f"{excluded_file} is missing: run finetune/overlap.py first so no near-copy of a dev/test receipt is trained on")
    excluded = {int(e["id"]) for e in json.loads(excluded_file.read_text(encoding="utf-8"))["excluded"]}
    train_ids = sorted(int(p.name[:3]) for p in args.train_dir.glob("*.gold.json"))
    kept = [i for i in train_ids if i not in excluded]
    val_ids = sorted(int(p.name[:3]) for p in args.val_dir.glob("*.gold.json"))
    print(f"train: {len(train_ids)} receipts, {len(train_ids) - len(kept)} dropped for overlap, {len(kept)} kept")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, folder, ids in (("train", args.train_dir, kept), ("val", args.val_dir, val_ids)):
        stats: dict = {}
        # Dev targets are never altered: scoring always uses the original labels.
        rows = examples(folder, ids, sources, args.ocr_targets if name == "train" else "keep", stats)
        print(
            f"{name}: RapidOCR text is missing {stats.get('amounts_missing', 0)} labelled amounts "
            f"in {stats.get('receipts_with_missing', 0)} receipts ({args.ocr_targets if name == 'train' else 'keep'}); "
            f"{stats.get('empty_ocr', 0)} photos where RapidOCR read nothing were skipped"
        )
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        chars = sorted(len(r["messages"][1]["content"]) + len(r["messages"][2]["content"]) for r in rows)
        print(f"{name}: {len(rows)} examples, chars p50 {chars[len(chars) // 2]}, max {chars[-1]}")
    (args.out / "manifest.json").write_text(
        json.dumps(
            {
                "train_ids": kept,
                "excluded": sorted(excluded),
                "val_ids": val_ids,
                "sources": sources,
                "ocr_targets": args.ocr_targets,
            },
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
