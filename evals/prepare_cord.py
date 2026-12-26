"""Download a CORD-v2 split (100 Indonesian receipts each, CC-BY-4.0, Park et al. 2019) and unpack it for the eval.

    python -m evals.prepare_cord                      # test split: scored once, for the README
    python -m evals.prepare_cord --split validation   # dev split: used for all prompt and rule development
    python -m evals.prepare_cord --split train        # 800 receipts, labels + gold OCR only (no images): error analysis
    python -m evals.prepare_cord --split train --images --out <dir>   # the same 800 with photos (~1.8 GB): fine-tuning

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


def _block(v) -> dict:
    """A few train receipts store sub_total / total as a list of blocks; merge them, later keys winning."""
    if isinstance(v, list):
        merged: dict = {}
        for part in v:
            if isinstance(part, dict):
                merged.update({k: x for k, x in part.items() if x})
        return merged
    return v or {}


def normalise(gt_parse: dict) -> dict:
    sub, tot = _block(gt_parse.get("sub_total")), _block(gt_parse.get("total"))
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


def download(url: str, dest: Path, workers: int = 8, chunk: int = 16 << 20, deadline_s: float = 60) -> None:
    """Parallel ranged download that resumes. Some connections to the CDN crawl at a few KB/s, so a chunk that
    misses its deadline is dropped and fetched again on a fresh connection."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
        size = int(r.headers["Content-Range"].split("/")[1])
    part, done_file = dest.with_suffix(".part"), dest.with_suffix(".done")
    done = set(json.loads(done_file.read_text())) if done_file.exists() and part.exists() else set()
    if not part.exists():
        with part.open("wb") as fh:
            fh.truncate(size)
    starts = [s for s in range(0, size, chunk) if s not in done]

    def fetch(start: int) -> int:
        end = min(start + chunk, size) - 1
        for attempt in range(8):
            try:
                began, buf = time.monotonic(), bytearray()
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    while piece := r.read(1 << 18):
                        buf += piece
                        if time.monotonic() - began > deadline_s:
                            raise TimeoutError("slow connection")
                if len(buf) != end - start + 1:
                    raise OSError(f"short read {len(buf)}")
                with part.open("r+b") as fh:
                    fh.seek(start)
                    fh.write(buf)
                return start
            except OSError:
                if attempt == 7:
                    raise
        return start

    with ThreadPoolExecutor(workers) as pool:
        for n, fut in enumerate(as_completed([pool.submit(fetch, s) for s in starts]), 1):
            done.add(fut.result())
            done_file.write_text(json.dumps(sorted(done)))
            if n % 8 == 0:
                print(f"    {dest.name}: {len(done) * chunk / size:.0%}", flush=True)
    part.replace(dest)
    done_file.unlink(missing_ok=True)


def prepare_train_full(root: Path) -> None:
    """All 800 train receipts with their photos (about 1.8 GB of parquet), for fine-tuning on real OCR output.
    Downloads everything first, then unpacks a few receipts at a time and hands memory back between files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw, out = root / "raw", root / "train"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for name in TRAIN_FILES:
        if not (raw / name).exists():
            print(f"  downloading {name}...", flush=True)
            download(BASE + name, raw / name)
    i = 0
    for name in TRAIN_FILES:
        pf = pq.ParquetFile(raw / name, memory_map=True, pre_buffer=False)
        # Each file is one 200-receipt row group: small batches keep decoded images to a few MB at a time.
        for batch in pf.iter_batches(batch_size=4, columns=["image", "ground_truth"], use_threads=False):
            for row in batch.to_pylist():
                png = out / f"{i:03d}.png"
                if not png.exists():
                    png.write_bytes(row["image"]["bytes"])
                if not (out / f"{i:03d}.gold.json").exists():
                    _write(out, i, row["ground_truth"])
                i += 1
        del pf
        pa.default_memory_pool().release_unused()
        print(f"  {name}: {i} receipts so far", flush=True)
    print(f"wrote {i} train receipts with images to {out}")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=[*FILES, "train"], default="test")
    ap.add_argument("--images", action="store_true", help="train only: download the full split, photos included")
    ap.add_argument("--out", type=Path, help="train --images: where to put raw/ and train/ (default .cache/cord)")
    args = ap.parse_args()
    split = args.split
    if split == "train" and args.images:
        prepare_train_full(args.out or CACHE / "cord")
        return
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
