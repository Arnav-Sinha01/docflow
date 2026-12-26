"""Fine-tuned small model: Qwen2.5 (0.5B or 1.5B) with a LoRA adapter trained on the CORD-v2 train split.

CORD labels line items and amounts but not merchant, date or invoice number, so the model is trained on the fields
it has labels for and the header fields come from the rule extractor. The prompt here is the one used in training
(finetune/build_data.py imports it), so the served model sees exactly what it was trained on.
"""

from __future__ import annotations

import json
import time

import httpx
from pydantic import BaseModel, Field, ValidationError

from ..config import Settings, get_settings
from ..schemas import Extraction, LineItem, Receipt
from .llm import LLMUnavailable, strict_schema
from .rules import RuleExtractor

SYSTEM = (
    "Extract the receipt below as JSON: every purchased line (name, quantity, price) and the subtotal, discount, "
    "service_charge, tax, total, cash and change. Copy each value exactly as printed. Use null when it is not printed."
)


class AmountItem(BaseModel):
    name: str
    quantity: str | None = None
    price: str | None = None


class ReceiptAmounts(BaseModel):
    """What the fine-tuned model returns: the CORD-labelled part of a Receipt."""

    items: list[AmountItem] = Field(default_factory=list)
    subtotal: str | None = None
    discount: str | None = None
    service_charge: str | None = None
    tax: str | None = None
    total: str | None = None
    cash: str | None = None
    change: str | None = None


AMOUNT_KEYS = ("subtotal", "discount", "service_charge", "tax", "total", "cash", "change")

MAX_FREE_TOKENS = 1500  # stops a runaway answer when no schema constrains it
CONTEXT = 4096


def user_message(text: str, max_chars: int = 6000) -> str:
    return f"Receipt text:\n\n{text[:max_chars]}"


def target_json(gold: dict) -> str:
    """The training target for one labelled receipt, in the same key order the model is asked for."""
    out = {
        "items": [{"name": i["name"], "quantity": i.get("quantity"), "price": i.get("price")} for i in gold.get("items") or []]
    }
    out.update({k: gold.get(k) for k in AMOUNT_KEYS})
    return json.dumps(ReceiptAmounts.model_validate(out).model_dump(), ensure_ascii=False)


def has_schema_shape(content: str) -> bool:
    """True if the answer is JSON with exactly the keys the schema asks for."""
    try:
        data = json.loads(content)
        ReceiptAmounts.model_validate(data)
    except (json.JSONDecodeError, ValidationError):
        return False
    return set(data) == set(ReceiptAmounts.model_fields) and all(set(i) == set(AmountItem.model_fields) for i in data["items"])


class FineTunedExtractor:
    name = "ft"

    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None) -> None:
        self.settings = settings or get_settings()
        url = self.settings.ft_ollama_url or self.settings.ollama_url
        self.client = client or httpx.Client(base_url=url, timeout=self.settings.llm_timeout_s)
        self.schema = strict_schema(ReceiptAmounts.model_json_schema())
        self.rules = RuleExtractor()

    def _chat(self, text: str) -> tuple[str, int]:
        """Returns (model output, requests used). Enforcing the schema makes Ollama several times slower on a model
        this small, so the first try goes without it, and only an answer with the wrong shape is asked for again."""
        content = self._request(text, {"num_predict": MAX_FREE_TOKENS})
        if has_schema_shape(content):
            return content, 1
        # A schema doesn't stop an endless list of items. No complete answer is longer than the context.
        return self._request(text, {"num_predict": CONTEXT}, format=self.schema), 2

    def _request(self, text: str, options: dict, **extra) -> str:
        payload = {
            "model": self.settings.ft_model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(text)}],
            "stream": False,
            # Ollama's default repeat penalty (1.1) works against copying: the total often repeats the subtotal or a price.
            "options": {"temperature": 0, "num_ctx": CONTEXT, "repeat_penalty": 1.0} | options,
        } | extra
        try:
            resp = self.client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Cannot reach the model server: {exc}") from exc
        if resp.status_code == 404:
            raise LLMUnavailable(f"Model '{self.settings.ft_model}' is not installed (see finetune/README.md)")
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")

    def extract(self, text: str) -> Extraction:
        started = time.perf_counter()
        content, requests = self._chat(text)
        ex = self.parse(content, text)
        ex.attempts = requests
        ex.latency_ms = (time.perf_counter() - started) * 1000
        return ex

    def parse(self, content: str, text: str) -> Extraction:
        """Model output (JSON text) plus the document text -> Extraction. Also used to score offline predictions."""
        try:
            amounts = ReceiptAmounts.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Fine-tuned model output failed validation: {str(exc)[:300]}") from exc
        header = self.rules.extract(text).receipt
        receipt = Receipt(
            merchant=header.merchant,
            date=header.date,
            invoice_number=header.invoice_number,
            currency=header.currency,
            items=[LineItem(name=i.name, quantity=i.quantity, price=i.price) for i in amounts.items],
            **{k: getattr(amounts, k) for k in AMOUNT_KEYS},
        )
        return Extraction(receipt=receipt, extractor=self.name, model=self.settings.ft_model)
