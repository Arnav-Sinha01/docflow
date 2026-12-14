"""Cost-aware cascade: free rules first; the LLM only for documents the rules can't make reconcile."""

from __future__ import annotations

import time

from ..schemas import Extraction
from ..validate import validate
from .llm import LLMExtractor, LLMUnavailable
from .rules import RuleExtractor


class CascadeExtractor:
    name = "cascade"

    def __init__(self, rules: RuleExtractor | None = None, llm: LLMExtractor | None = None, tolerance: float = 0.005):
        self.rules, self._llm, self.tolerance = rules or RuleExtractor(), llm, tolerance

    @property
    def llm(self) -> LLMExtractor:
        if self._llm is None:
            self._llm = LLMExtractor()
        return self._llm

    def extract(self, text: str) -> Extraction:
        started = time.perf_counter()
        first = validate(self.rules.extract(text), self.tolerance)
        if not first.needs_review:
            first.extractor = "cascade:rules"
            return first
        try:
            second = validate(self.llm.extract(text), self.tolerance)
        except (LLMUnavailable, ValueError):
            first.extractor = "cascade:rules(llm-unavailable)"
            return first
        # Keep whichever result has fewer blocking problems; ties go to the LLM.
        errors = lambda e: sum(i.severity == "error" for i in e.issues)  # noqa: E731
        best = second if errors(second) <= errors(first) else first
        best.extractor = "cascade:llm" if best is second else "cascade:rules(llm-rejected)"
        best.latency_ms = (time.perf_counter() - started) * 1000
        return best
