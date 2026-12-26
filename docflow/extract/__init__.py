from .cascade import CascadeExtractor
from .finetuned import FineTunedExtractor
from .llm import LLMExtractor, LLMUnavailable
from .rules import RuleExtractor

__all__ = ["CascadeExtractor", "FineTunedExtractor", "LLMExtractor", "LLMUnavailable", "RuleExtractor", "build_extractor"]

EXTRACTORS = ("rules", "llm", "cascade", "ft", "cascade-ft")


def build_extractor(name: str):
    if name == "rules":
        return RuleExtractor()
    if name == "llm":
        return LLMExtractor()
    if name == "cascade":
        return CascadeExtractor()
    if name == "ft":
        return FineTunedExtractor()
    if name == "cascade-ft":
        return CascadeExtractor(models=[FineTunedExtractor(), LLMExtractor()])
    raise ValueError(f"Unknown extractor '{name}' (expected one of {', '.join(EXTRACTORS)})")
