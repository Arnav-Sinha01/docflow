"""Score saved dev-set predictions from train_lora.py with exactly the metrics the main eval uses.

    python -m finetune.score_preds F:/mission-ml/runs/r1/epoch2/val_preds.jsonl

Predictions are replayed through FineTunedExtractor.parse (header fields from rules, amounts from the model) and
then validated, so totals accuracy, field F1, item F1 and the auto-approve rate mean the same as in evals/results.
Latency here is meaningless (replayed); serve the chosen adapter through Ollama for real timings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import evals.run_eval as ev
from docflow.extract.finetuned import AMOUNT_KEYS, FineTunedExtractor
from docflow.schemas import parse_amount, printed_amounts


class Replay:
    """Looks up the saved model output for a document's text instead of calling a model."""

    name = "ft"

    def __init__(self, outputs: dict[str, str]):
        self.outputs, self.parser = outputs, FineTunedExtractor(client=object())  # never sends a request

    def extract(self, text: str):
        return self.parser.parse(self.outputs[text], text)


def not_in_text(pred: dict, text: str) -> tuple[int, int]:
    """(amounts the model returned, how many of them appear nowhere in its input text): misreads and repairs of OCR errors."""
    seen = printed_amounts(text)
    values = [pred.get(k) for k in AMOUNT_KEYS] + [i.get("price") for i in pred.get("items") or []]
    parsed = [abs(v) for v in map(parse_amount, values) if v is not None]
    return len(parsed), sum(v not in seen for v in parsed)


def score(preds: Path, split: str = "validation") -> dict:
    ev.DATA = ev.ROOT / ".cache" / "cord" / split
    rows = [json.loads(line) for line in preds.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {}
    for source in sorted({r["source"] for r in rows}):
        outputs = {ev.ocr_text(r["id"], source): r["output"] for r in rows if r["source"] == source}
        res = ev.run("ft", source, None, split, fresh=True, tag=f"replay-{preds.parent.name}", extractor=Replay(outputs))
        summary[source] = {
            "total_accuracy": res["total_accuracy"],
            "fields_f1": round(res["fields_micro"]["f1"], 3),
            "items_f1": round(res["items"]["f1"], 3),
            "auto_approved": res["auto_approved_rate"],
            "acc_when_auto": res["total_accuracy_auto_approved"],
            "auto_wrong": sum(d["auto_approved"] and not d["total_correct"] for d in res["per_doc"]),
            "failures": res["extraction_failures"],
        }
        returned = missing = 0
        for d in res["per_doc"]:
            a, b = not_in_text(d["pred"], ev.ocr_text(d["id"], source))
            returned, missing = returned + a, missing + b
        summary[source]["amounts_not_in_text"] = f"{missing}/{returned}"
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", type=Path, nargs="+")
    ap.add_argument("--split", default="validation")
    args = ap.parse_args()
    for p in args.preds:
        result = score(p, args.split)
        (p.parent / "val_scores.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(p.parent, json.dumps(result))


if __name__ == "__main__":
    main()
