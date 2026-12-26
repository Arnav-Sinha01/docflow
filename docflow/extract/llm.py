"""LLM extractor: a local model (Ollama) constrained to the Receipt JSON schema, validated with pydantic, retried with feedback."""

from __future__ import annotations

import json
import time

import httpx
from pydantic import ValidationError

from ..config import Settings, get_settings
from ..schemas import Extraction, Receipt

SYSTEM = """You extract structured data from receipts and invoices.
Rules:
- Copy every amount exactly as printed (keep separators like 45.000 or 1,234.50). Never calculate or invent values.
- Use null for anything that is not printed on the document.
- items: one entry per purchased product or service line, in document order. quantity is the count printed for that
  line; price is the line total printed for that line.
- total is the final amount to pay. cash is the money tendered; change is what was returned.
- Do not treat subtotal, tax, service, discount, cash or change lines as items.
- currency only if a currency code or symbol is printed; otherwise null."""

# One synthetic worked example (not from any eval set): small models copy fields far more reliably after seeing one.
EXAMPLE_TEXT = """GREEN LEAF CAFE
Bill No: 4471   12/05/2024
2 Iced Latte @25.000 50.000
1 Banana Bread 18.500
Subtotal: 68.500
Tax 10%: 6.850
Service: 0
TOTAL 75.350
CASH 100.000
CHANGE 24.650"""
EXAMPLE_JSON = {
    "merchant": "GREEN LEAF CAFE",
    "date": "12/05/2024",
    "invoice_number": "4471",
    "currency": None,
    "items": [
        {"name": "Iced Latte", "quantity": "2", "unit_price": "25.000", "price": "50.000"},
        {"name": "Banana Bread", "quantity": "1", "unit_price": None, "price": "18.500"},
    ],
    "subtotal": "68.500",
    "discount": None,
    "service_charge": "0",
    "tax": "6.850",
    "total": "75.350",
    "cash": "100.000",
    "change": "24.650",
}


def strict_schema(schema: dict) -> dict:
    """Make every property required (still nullable). With optional keys, constrained decoding lets a small model
    silently drop fields such as subtotal or tax; required-but-nullable forces an explicit value or null for each."""

    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
        return node

    import copy

    return fix(copy.deepcopy(schema))


class LLMUnavailable(RuntimeError):
    """The model server is down or the model is not installed."""


class LLMExtractor:
    name = "llm"

    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = client or httpx.Client(base_url=self.settings.ollama_url, timeout=self.settings.llm_timeout_s)
        self.schema = strict_schema(Receipt.model_json_schema())

    def _chat(self, messages: list[dict]) -> str:
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "format": self.schema,  # Ollama structured outputs: decoding is constrained to this JSON schema
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": 4096},
        }
        if self.settings.llm_repeat_penalty is not None:
            payload["options"]["repeat_penalty"] = self.settings.llm_repeat_penalty
        try:
            resp = self.client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Cannot reach the model server at {self.settings.ollama_url}: {exc}") from exc
        if resp.status_code == 404:
            raise LLMUnavailable(f"Model '{self.settings.model}' is not installed. Run: ollama pull {self.settings.model}")
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")

    def extract(self, text: str) -> Extraction:
        started = time.perf_counter()
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Document text:\n\n{EXAMPLE_TEXT}"},
            {"role": "assistant", "content": json.dumps(EXAMPLE_JSON)},
            {"role": "user", "content": f"Document text:\n\n{text[:12000]}"},
        ]
        last_error = ""
        for attempt in range(1, self.settings.llm_max_attempts + 1):
            content = self._chat(messages)
            try:
                receipt = Receipt.model_validate(json.loads(content))
                return Extraction(
                    receipt=receipt,
                    extractor=self.name,
                    model=self.settings.model,
                    attempts=attempt,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)[:500]
                messages += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That output was invalid: {last_error}\nReturn corrected JSON only."},
                ]
        raise ValueError(f"Model output failed validation after {self.settings.llm_max_attempts} attempts: {last_error}")
