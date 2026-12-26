"""Eval gate (a regression check, not a quality score): on 20 committed dev receipts, scores must not drop below
the floors recorded in the fixture, and no more receipts may be auto-approved with a wrong total.

Rebuild the floors on purpose with `python -m evals.ci_fixture build` (and `record-ft`) when a change is meant to
move them, and say why in the commit.
"""

import json

import pytest

from docflow.extract import FineTunedExtractor, RuleExtractor
from evals.ci_fixture import FIXTURE, score

DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))
SOURCES = ("gold_text", "rapidocr_text")


def _at_least(got: dict, floor: dict) -> None:
    for k, v in floor.items():
        if k == "auto_approved_wrong":  # a ceiling: more wrong receipts skipping review is the worst regression
            assert got[k] <= v, f"{got[k]} receipts auto-approved with a wrong total (ceiling {v})"
        else:
            assert got[k] >= v - 1e-9, f"{k} fell to {got[k]} (floor {v})"


@pytest.mark.parametrize("source", SOURCES)
def test_rules_hold_their_scores(source):
    rules = RuleExtractor()
    _at_least(score(lambda t, _i: rules.extract(t), DATA["receipts"], source), DATA["floors"]["rules"][source])


@pytest.mark.parametrize("source", SOURCES)
def test_recorded_finetuned_outputs_still_parse_and_score(source):
    if "ft" not in DATA["recorded"]:
        pytest.skip("no recorded fine-tuned outputs yet")
    outputs = DATA["recorded"]["ft"]["outputs"][source]
    ft = FineTunedExtractor(client=object())  # replay only: no requests are sent
    got = score(lambda t, i: ft.parse(outputs[str(i)], t), DATA["receipts"], source)
    _at_least(got, DATA["floors"]["ft_replay"][source])
