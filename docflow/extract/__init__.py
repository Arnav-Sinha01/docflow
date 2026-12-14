from .cascade import CascadeExtractor
from .llm import LLMExtractor, LLMUnavailable
from .rules import RuleExtractor

__all__ = ["CascadeExtractor", "LLMExtractor", "LLMUnavailable", "RuleExtractor", "build_extractor"]


def build_extractor(name: str):
    if name == "rules":
        return RuleExtractor()
    if name == "llm":
        return LLMExtractor()
    if name == "cascade":
        return CascadeExtractor()
    raise ValueError(f"Unknown extractor '{name}' (expected rules, llm or cascade)")
