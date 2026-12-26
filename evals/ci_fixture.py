"""A small, committed slice of the dev set so CI can catch extraction regressions without a GPU or a model server.

This is a regression check, not a quality score: the rules were tuned on the validation split, and 5 of these 20
receipts (ids 4, 6, 12, 16, 17) are near-copies of train receipts. Quality numbers come from the test split.

    python -m evals.ci_fixture build              # 20 CORD validation receipts: both OCR texts + labels, and score floors
    python -m evals.ci_fixture record-ft          # add the served fine-tuned model's raw outputs for those receipts

tests/test_eval_gate.py re-scores the rule extractor on these receipts, and replays the recorded model outputs
through the real parser, merge and validation code. A change that lowers either score below its floor fails CI.
The receipts are CORD v2 (CC BY 4.0, Park et al. 2019), validation split, ids 0-19.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "cord_dev20.json"
VAL = ROOT / ".cache" / "cord" / "validation"
IDS = list(range(20))


def score(extract, receipts: list[dict], source: str) -> dict:
    """Totals accuracy, field micro-F1, auto-approve rate, and the count that matters most: receipts auto-approved
    with a wrong total (they would skip human review)."""
    from docflow.validate import validate

    from .metrics import field_counts, prf, same_amount

    right = auto = auto_wrong = 0
    counts = [0, 0, 0]
    for r in receipts:
        try:
            ex = validate(extract(r[source], r["id"]), text=r[source])
            pred = ex.receipt.model_dump()
            approved = not ex.needs_review
        except ValueError:
            pred, approved = {"items": []}, False
        ok = same_amount(pred.get("total"), r["gold"].get("total"))
        right += ok
        auto += approved
        auto_wrong += approved and not ok
        for c in field_counts(pred, r["gold"]).values():
            counts = [a + b for a, b in zip(counts, c, strict=True)]
    n = len(receipts)
    return {
        "total_accuracy": right / n,
        "field_f1": round(prf(*counts)["f1"], 4),
        "auto_approved": auto / n,
        "auto_approved_wrong": auto_wrong,
    }


def build() -> None:
    from docflow.extract import RuleExtractor

    receipts = [
        {
            "id": i,
            "gold_text": (VAL / f"{i:03d}.goldocr.txt").read_text(encoding="utf-8"),
            "rapidocr_text": (VAL / f"{i:03d}.rapidocr.txt").read_text(encoding="utf-8"),
            "gold": json.loads((VAL / f"{i:03d}.gold.json").read_text(encoding="utf-8")),
        }
        for i in IDS
    ]
    rules = RuleExtractor()
    floors = {s: score(lambda t, _i: rules.extract(t), receipts, s) for s in ("gold_text", "rapidocr_text")}
    old = json.loads(FIXTURE.read_text(encoding="utf-8")) if FIXTURE.exists() else {}
    data = {
        "source": "CORD v2 validation split, ids 0-19 (CC BY 4.0, Park et al. 2019)",
        "receipts": receipts,
        "floors": {"rules": floors, **{k: v for k, v in old.get("floors", {}).items() if k != "rules"}},
        "recorded": old.get("recorded", {}),
    }
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("rules floors", floors)


def record_ft() -> None:
    """Ask the served fine-tuned model for each fixture receipt and store its raw output and the scores it gets."""
    from docflow.config import get_settings
    from docflow.extract import FineTunedExtractor

    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    ft = FineTunedExtractor()
    recorded = {s: {str(r["id"]): ft._chat(r[s])[0] for r in data["receipts"]} for s in ("gold_text", "rapidocr_text")}
    data["recorded"]["ft"] = {"model": get_settings().ft_model, "outputs": recorded}
    data["floors"]["ft_replay"] = {
        s: score(lambda t, i, s=s: ft.parse(recorded[s][str(i)], t), data["receipts"], s) for s in recorded
    }
    FIXTURE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ft replay floors", data["floors"]["ft_replay"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"build": build, "record-ft": record_ft}[sys.argv[1]]()
