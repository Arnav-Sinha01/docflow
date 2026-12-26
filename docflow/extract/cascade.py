"""Cost-aware cascade: free rules first, then each model in order, stopping at the first result that reconciles.

The default is rules then the 3B model. With the fine-tuned small model in between (rules, ft, 3B), most documents
the rules miss never reach the slower model.
"""

from __future__ import annotations

import time

from ..schemas import Extraction
from ..validate import validate
from .llm import LLMExtractor, LLMUnavailable
from .rules import RuleExtractor


def _errors(ex: Extraction) -> int:
    return sum(i.severity == "error" for i in ex.issues)


class CascadeExtractor:
    name = "cascade"

    def __init__(
        self,
        rules: RuleExtractor | None = None,
        llm: LLMExtractor | None = None,
        tolerance: float = 0.005,
        models: list | None = None,
    ):
        """`models` are tried in order after the rules; by default just the LLM extractor (created on first use)."""
        self.rules, self._llm, self.tolerance, self._models = rules or RuleExtractor(), llm, tolerance, models

    @property
    def llm(self) -> LLMExtractor:
        if self._llm is None:
            self._llm = LLMExtractor()
        return self._llm

    @property
    def models(self) -> list:
        return self._models if self._models is not None else [self.llm]

    def extract(self, text: str) -> Extraction:
        started = time.perf_counter()
        best = validate(self.rules.extract(text), self.tolerance, text)
        tried: list[str] = []
        if not best.needs_review:
            best.extractor, best.stages_tried = "cascade:rules", []
            return best
        unavailable = []
        for model in self.models:
            try:
                result = validate(model.extract(text), self.tolerance, text)
            except LLMUnavailable:
                unavailable.append(model.name)
                continue
            except ValueError:  # called, but its output never passed schema validation
                tried.append(model.name)
                continue
            tried.append(model.name)
            # Keep whichever result has fewer blocking problems; ties go to the later (larger) model.
            if _errors(result) <= _errors(best):
                best = result
            if not best.needs_review:
                break
        if best.extractor == "rules":
            reason = "rejected" if tried else "unavailable"
            names = "+".join(tried or unavailable)
            best.extractor = f"cascade:rules({names}-{reason})"
        else:
            best.extractor = f"cascade:{best.extractor}"
        best.stages_tried = tried
        best.latency_ms = (time.perf_counter() - started) * 1000
        return best
