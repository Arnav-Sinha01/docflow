"""Score an extractor on CORD-v2 test receipts.

python -m evals.prepare_cord                                  # once
python -m evals.run_eval --extractor rules --ocr gold         # gold OCR isolates extraction quality
python -m evals.run_eval --extractor llm   --ocr rapidocr     # full pipeline: image -> OCR -> LLM -> validation
python -m evals.run_eval --report                             # rebuild evals/results/README.md from saved runs
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from docflow.config import get_settings
from docflow.extract import EXTRACTORS, build_extractor
from docflow.ocr import ocr_image
from docflow.validate import validate

from .metrics import FIELDS, field_counts, match_items, prf, same_amount

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / ".cache" / "cord" / "test"  # switched by --split
RESULTS = ROOT / "evals" / "results"


def ocr_text(i: int, source: str) -> str:
    if source == "gold":
        return (DATA / f"{i:03d}.goldocr.txt").read_text(encoding="utf-8")
    cached = DATA / f"{i:03d}.rapidocr.txt"
    if not cached.exists():
        cached.write_text(ocr_image((DATA / f"{i:03d}.png").read_bytes()).text, encoding="utf-8")
    return cached.read_text(encoding="utf-8")


def score_one(extractor, i: int, source: str) -> dict:
    gold = json.loads((DATA / f"{i:03d}.gold.json").read_text(encoding="utf-8"))
    text = ocr_text(i, source)
    started = time.perf_counter()
    failed = False
    try:
        ex = validate(extractor.extract(text), get_settings().amount_tolerance, text)
        pred = ex.receipt.model_dump()
        attempts, issues = ex.attempts, [x.code for x in ex.issues if x.severity == "error"]
        stages = ex.stages_tried if ex.extractor.startswith("cascade") else [ex.extractor]
    except ValueError:
        failed = True
        pred, attempts, issues = {"items": []}, get_settings().llm_max_attempts, ["extraction_failed"]
        stages = [getattr(extractor, "name", "llm")]
    latency = (time.perf_counter() - started) * 1000
    return {
        "id": i,
        "total_correct": same_amount(pred.get("total"), gold.get("total")),
        "auto_approved": not issues,
        "issues": issues,
        "attempts": attempts,
        "used_llm": "llm" in stages,
        "used_ft": "ft" in stages,
        "stage": "failed" if failed else ex.extractor,
        "pred": json.loads(json.dumps(pred, default=str)),
        "latency_ms": latency,
        "failed": failed,
        "field_counts": {f: list(c) for f, c in field_counts(pred, gold).items()},
        "item_counts": list(match_items(pred.get("items") or [], gold["items"])),
    }


def model_label(extractor_name: str) -> str | None:
    s = get_settings()
    return {"rules": None, "ft": s.ft_model, "cascade-ft": f"{s.ft_model}+{s.model}"}.get(extractor_name, s.model)


def run_name(extractor_name: str, tag: str = "") -> str:
    """File-name part that identifies a configuration, so runs of different models or prompts never overwrite each other.
    The original rules / llm / cascade runs with the default 3B keep their short names."""
    model = model_label(extractor_name)
    default = extractor_name in ("rules", "llm", "cascade") and model in (None, "qwen2.5:3b")
    name = extractor_name if default else f"{extractor_name}_{model}"
    return (name + (f"_{tag}" if tag else "")).replace(":", "-").replace("+", "_")


def run(
    extractor_name: str,
    source: str,
    limit: int | None,
    split: str = "test",
    fresh: bool = False,
    tag: str = "",
    extractor=None,
) -> dict:
    """Score every receipt, checkpointing each one, so a run that gets interrupted resumes where it stopped."""
    extractor = extractor or build_extractor(extractor_name)
    ids = sorted(int(p.name[:3]) for p in DATA.glob("*.gold.json"))[:limit]
    model = model_label(extractor_name) or "none"
    name = (
        f"{extractor_name}_{model.replace(':', '-')}"
        if extractor_name in ("rules", "llm", "cascade") and not tag
        else run_name(extractor_name, tag)
    )
    checkpoint = ROOT / ".cache" / "checkpoints" / f"{split}_{source}_{name}.jsonl"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if fresh:
        checkpoint.unlink(missing_ok=True)
    done: dict[int, dict] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
        if done:
            print(f"  resuming: {len(done)} receipts already scored", flush=True)
    with checkpoint.open("a", encoding="utf-8") as fh:
        for n, i in enumerate(ids, 1):
            if i not in done:
                done[i] = score_one(extractor, i, source)
                fh.write(json.dumps(done[i], ensure_ascii=False) + "\n")
                fh.flush()
            if n % 10 == 0:
                print(f"  {n}/{len(ids)}", flush=True)
    records = [done[i] for i in ids]

    counts = {f: [0, 0, 0] for f in FIELDS}
    items = [0, 0, 0]
    for rec in records:
        for f, c in rec["field_counts"].items():
            counts[f] = [a + b for a, b in zip(counts[f], c, strict=True)]
        items = [a + b for a, b in zip(items, rec["item_counts"], strict=True)]
    latencies = [rec["latency_ms"] for rec in records]
    failures = sum(rec["failed"] for rec in records)
    keep = ("id", "total_correct", "auto_approved", "issues", "attempts", "used_llm", "used_ft", "stage", "pred")
    per_doc = [{k: rec.get(k) for k in keep} for rec in records]

    auto = [d for d in per_doc if d["auto_approved"]]
    review = [d for d in per_doc if not d["auto_approved"]]
    micro = prf(*(sum(c[k] for c in counts.values()) for k in range(3)))
    return {
        "extractor": extractor_name,
        "tag": tag,
        "model": model_label(extractor_name),
        "llm_repeat_penalty": get_settings().llm_repeat_penalty,
        "llm_share": sum(bool(d["used_llm"]) for d in per_doc) / len(per_doc),
        "ft_share": sum(bool(d["used_ft"]) for d in per_doc) / len(per_doc),
        "ocr": source,
        "n": len(ids),
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "fields": {f: prf(*c) for f, c in counts.items()},
        "fields_micro": micro,
        "items": prf(*items),
        "total_accuracy": sum(d["total_correct"] for d in per_doc) / len(per_doc),
        "auto_approved_rate": len(auto) / len(per_doc),
        "total_accuracy_auto_approved": sum(d["total_correct"] for d in auto) / len(auto) if auto else None,
        "total_accuracy_flagged": sum(d["total_correct"] for d in review) / len(review) if review else None,
        "extraction_failures": failures,
        "mean_attempts": statistics.mean(d["attempts"] for d in per_doc),
        "latency_ms_p50": statistics.median(latencies),
        "latency_ms_p95": sorted(latencies)[max(0, int(round(0.95 * len(latencies))) - 1)],
        "per_doc": per_doc,
    }


def _secs(ms: float) -> str:
    return f"{ms:.1f} ms" if ms < 100 else f"{ms / 1000:.1f} s"


def report() -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob("*.json")]
    order = {"gold": 0, "rapidocr": 1, "rules": 0, "llm": 1, "cascade": 2, "ft": 3, "cascade-ft": 4}
    runs.sort(key=lambda r: (order[r["ocr"]], order[r["extractor"]], r.get("model") or ""))
    label = {
        "rules": "Regex baseline",
        "llm": "LLM only",
        "cascade": "Cascade (rules → LLM on failure)",
        "ft": "Short amounts prompt, one model",
        "cascade-ft": "Cascade (rules → fine-tuned → 3B)",
    }
    lines = [
        "# DocFlow extraction eval: CORD-v2 test split",
        "",
        "100 real Indonesian receipts (CC-BY-4.0). *Gold OCR* uses the dataset's own text, so it isolates extraction. "
        "*RapidOCR* runs the full pipeline from the photo.",
        "",
        "| Extractor | OCR | Total acc. | Field F1 (micro) | Item F1 | Auto-approved | Total acc. when auto-approved | Fine-tuned calls | 3B calls | Extraction p50 / p95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        name = label[r["extractor"]] + (f" (`{r['model']}`)" if r["model"] else "") + (f" [{r['tag']}]" if r.get("tag") else "")
        auto_acc = "n/a" if r["total_accuracy_auto_approved"] is None else f"{r['total_accuracy_auto_approved']:.1%}"
        lines.append(
            f"| {name} | {r['ocr']} | {r['total_accuracy']:.1%} | {r['fields_micro']['f1']:.3f} | {r['items']['f1']:.3f} | "
            f"{r['auto_approved_rate']:.0%} | {auto_acc} | {r.get('ft_share', 0):.0%} | {r.get('llm_share', 0):.0%} | "
            f"{_secs(r['latency_ms_p50'])} / {_secs(r['latency_ms_p95'])} |"
        )
    lines += ["", "## Per-field F1", "", "| Extractor | OCR | " + " | ".join(FIELDS) + " |", "|---|---|" + "---:|" * len(FIELDS)]
    for r in runs:
        lines.append(
            f"| {label[r['extractor']]} | {r['ocr']} | " + " | ".join(f"{r['fields'][f]['f1']:.2f}" for f in FIELDS) + " |"
        )
    lines += [
        "",
        "Field F1 counts a wrong value as both a false positive and a false negative. Items match on an identical "
        "line price plus a similar name (token-set ratio ≥ 70). *Auto-approved* = no validation errors "
        "(total present, arithmetic reconciles). Those receipts skip the human review queue. Latency is extraction only "
        "(OCR text is cached between runs); the LLM ran locally on a 4 GB laptop GPU.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=list(EXTRACTORS), default="rules")
    ap.add_argument("--ocr", choices=["gold", "rapidocr"], default="gold")
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--split", choices=["test", "validation", "train"], default="test", help="develop on validation/train, report on test"
    )
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore checkpoints from earlier, interrupted runs")
    ap.add_argument("--tag", default="", help="names the configuration (prompt, quantisation...) in result and checkpoint files")
    args = ap.parse_args()
    global DATA
    DATA = ROOT / ".cache" / "cord" / args.split
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.report and args.split != "test":
        result = run(args.extractor, args.ocr, args.limit, args.split, args.fresh, args.tag)
        dev = ROOT / ".cache" / "dev_runs"
        dev.mkdir(exist_ok=True)
        (dev / f"{args.split[:3]}_{args.ocr}_{run_name(args.extractor, args.tag)}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8"
        )
        print(
            "DEV",
            {k: result[k] for k in ("total_accuracy", "auto_approved_rate", "total_accuracy_auto_approved")},
            "fields F1",
            round(result["fields_micro"]["f1"], 3),
            "items F1",
            round(result["items"]["f1"], 3),
        )
        return
    if not args.report:
        result = run(args.extractor, args.ocr, args.limit, args.split, args.fresh, args.tag)
        suffix = f"_n{args.limit}" if args.limit else ""
        (RESULTS / f"{args.ocr}_{run_name(args.extractor, args.tag)}{suffix}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8"
        )
        print(
            {k: result[k] for k in ("total_accuracy", "auto_approved_rate", "total_accuracy_auto_approved", "latency_ms_p50")},
            "fields F1",
            round(result["fields_micro"]["f1"], 3),
            "items F1",
            round(result["items"]["f1"], 3),
        )
    (RESULTS / "README.md").write_text(report(), encoding="utf-8")


if __name__ == "__main__":
    main()
