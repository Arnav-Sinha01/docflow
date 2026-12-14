"""Turn a PDF or an image into reading-order text lines.

PDFs with a text layer are read directly (exact, instant). Scans and photos go through RapidOCR (ONNX, CPU, no
system dependencies), and the detected words are regrouped into visual rows so "Coffee   2   45.000" stays one line.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED = IMAGE_TYPES | {".pdf"}


class UnsupportedDocument(ValueError):
    pass


@dataclass
class Box:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return max(1.0, self.y1 - self.y0)


@dataclass
class OcrResult:
    text: str
    source: str  # "pdf-text", "ocr"
    pages: int
    mean_confidence: float | None = None


def group_rows(boxes: list[Box]) -> list[str]:
    """Group word boxes into rows: a box joins a row when its vertical centre lies within half a line height."""
    rows: list[list[Box]] = []
    for box in sorted(boxes, key=lambda b: (b.cy, b.x0)):
        for row in rows:
            ref = row[-1]
            if abs(box.cy - sum(b.cy for b in row) / len(row)) <= 0.5 * max(ref.h, box.h):
                row.append(box)
                break
        else:
            rows.append([box])
    rows.sort(key=lambda r: min(b.cy for b in r))
    return [" ".join(b.text for b in sorted(row, key=lambda b: b.x0)) for row in rows]


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_image(data: bytes) -> OcrResult:
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    result, _ = _engine()(np.asarray(img))
    boxes = []
    for quad, text, score in result or []:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        boxes.append(Box(text=text, x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys), score=float(score)))
    conf = sum(b.score for b in boxes) / len(boxes) if boxes else None
    return OcrResult(text="\n".join(group_rows(boxes)), source="ocr", pages=1, mean_confidence=conf)


def read_document(data: bytes, filename: str) -> OcrResult:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedDocument(f"Unsupported file type '{suffix or '?'}'. Supported: {', '.join(sorted(SUPPORTED))}")
    if suffix in IMAGE_TYPES:
        return ocr_image(data)

    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        text = "\n".join(page.get_text("text", sort=True) for page in doc).strip()
        if len(text) >= 20:
            return OcrResult(text=text, source="pdf-text", pages=doc.page_count)
        # Scanned PDF: rasterise each page and OCR it.
        parts, confs = [], []
        for page in doc:
            res = ocr_image(page.get_pixmap(dpi=200).tobytes("png"))
            parts.append(res.text)
            if res.mean_confidence is not None:
                confs.append(res.mean_confidence)
        return OcrResult(
            text="\n".join(parts), source="ocr", pages=doc.page_count, mean_confidence=sum(confs) / len(confs) if confs else None
        )
