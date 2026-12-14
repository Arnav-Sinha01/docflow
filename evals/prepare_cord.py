"""Download a CORD-v2 split (100 Indonesian receipts each, CC-BY-4.0, Park et al. 2019) and unpack it for the eval.

    python -m evals.prepare_cord                      # test split: scored once, for the README
    python -m evals.prepare_cord --split validation   # dev split: used for all prompt and rule development
    python -m evals.prepare_cord --split train        # 800 receipts, labels + gold OCR only (no images): error analysis

Writes .cache/cord/<split>/<id>.png, <id>.gold.json (normalised labels) and <id>.goldocr.txt (the dataset's own OCR words,
grouped into rows). Nothing from the dataset is committed to the repository.
"""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
BASE = "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data/"
FILES = {
    "test": "test-00000-of-00001-9c204eb3f4e11791.parquet",
    "validation": "validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
}
# The train split is ~1.8 GB of parquet, almost all image bytes. HTTP range reads fetch only the label column.
TRAIN_FILES = [
    "train-00000-of-00004-b4aaeceff1d90ecb.parquet",
    "train-00001-of-00004-7dbbe248962764c5.parquet",
    "train-00002-of-00004-688fe1305a55e5cc.parquet",
    "train-00003-of-00004-2d0cd200555ed7fd.parquet",
]


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file that fetches only the byte ranges pyarrow asks for."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _first(v):
    if isinstance(v, list):
        return v[-1] if v else None
    return v


def normalise(gt_parse: dict) -> dict:
    sub, tot = gt_parse.get("sub_total") or {}, gt_parse.get("total") or {}
    menu = gt_parse.get("menu") or []
    menu = [menu] if isinstance(menu, dict) else menu
    items = [
        {"name": _first(m.get("nm")), "quantity": _first(m.get("cnt")), "price": _first(m.get("price"))}
        for m in menu
        if isinstance(m, dict) and m.get("nm")
    ]
    return {
        "subtotal": _first(sub.get("subtotal_price")),
        "discount": _first(sub.get("discount_price")),
        "service_charge": _first(sub.get("service_price")),
        "tax": _first(sub.get("tax_price")),
        "total": _first(tot.get("total_price")),
        "cash": _first(tot.get("cashprice")),
        "change": _first(tot.get("changeprice")),
        "items": items,
    }


def gold_ocr_text(valid_line: list[dict]) -> str:
    rows: dict[int, list[tuple[float, float, str]]] = {}
    for line in valid_line:
        for w in line["words"]:
            q = w["quad"]
            rows.setdefault(w["row_id"], []).append((min(q["y1"], q["y2"]), min(q["x1"], q["x4"]), w["text"]))
    ordered = sorted(rows.values(), key=lambda ws: min(y for y, _, _ in ws))
    return "\n".join(" ".join(t for _, _, t in sorted(ws, key=lambda w: w[1])) for ws in ordered)


def _write(out: Path, i: int, ground_truth: str) -> None:
    gt = json.loads(ground_truth)
    (out / f"{i:03d}.gold.json").write_text(json.dumps(normalise(gt["gt_parse"]), ensure_ascii=False, indent=1), encoding="utf-8")
    (out / f"{i:03d}.goldocr.txt").write_text(gold_ocr_text(gt["valid_line"]), encoding="utf-8")


def prepare_train_labels() -> None:
    import pyarrow.parquet as pq

    out = CACHE / "cord" / "train"
    out.mkdir(parents=True, exist_ok=True)
    i = 0
    for name in TRAIN_FILES:
        remote = io.BufferedReader(RangeFile(BASE + name), buffer_size=1 << 20)
        for gt in pq.ParquetFile(remote).read(columns=["ground_truth"]).column("ground_truth").to_pylist():
            _write(out, i, gt)
            i += 1
        print(f"  {name}: {i} receipts so far")
    print(f"wrote {i} receipt labels to {out} (gold OCR only; no images)")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=[*FILES, "train"], default="test")
    split = ap.parse_args().split
    if split == "train":
        prepare_train_labels()
        return

    import pyarrow.parquet as pq

    parquet = CACHE / f"cord_{split}.parquet"
    if not parquet.exists():
        CACHE.mkdir(exist_ok=True)
        print(f"downloading CORD-v2 {split} split (about 240 MB)...")
        urllib.request.urlretrieve(BASE + FILES[split], parquet)
    OUT = CACHE / "cord" / split
    OUT.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(parquet)
    for i, row in enumerate(table.to_pylist()):
        (OUT / f"{i:03d}.png").write_bytes(row["image"]["bytes"])
        _write(OUT, i, row["ground_truth"])
    print(f"wrote {table.num_rows} receipts to {OUT}")


if __name__ == "__main__":
    main()
