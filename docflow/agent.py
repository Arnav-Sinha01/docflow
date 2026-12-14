"""A small tool-using agent: a local model answers questions about the documents by calling DocFlow's query tools.

    python -m docflow.agent "How much did we spend per merchant in March 2024?"

The model can only *read* through this agent: approving stays a human (or explicit MCP) action.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date

import httpx
from sqlalchemy.orm import Session

from . import tools
from .config import Settings, get_settings
from .db import init_db, session_factory

TOOLS = {
    "search_documents": tools.search_documents,
    "document_details": tools.document_details,
    "review_queue": tools.review_queue,
    "spend_summary": tools.spend_summary,
    "queue_stats": tools.queue_stats,
}

SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": tools.search_documents.__doc__,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "merchant name or any text on the document"},
                    "status": {"type": "string", "enum": ["auto_approved", "needs_review", "approved", "rejected"]},
                    "date_from": {"type": "string", "description": "YYYY-MM-DD. Omit unless the user names a period."},
                    "date_to": {"type": "string", "description": "YYYY-MM-DD. Omit unless the user names a period."},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "document_details",
            "description": tools.document_details.__doc__,
            "parameters": {"type": "object", "properties": {"document_id": {"type": "string"}}, "required": ["document_id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "review_queue",
            "description": tools.review_queue.__doc__,
            "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spend_summary",
            "description": tools.spend_summary.__doc__,
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {"type": "string", "enum": ["merchant", "month"]},
                    "date_from": {"type": "string", "description": "YYYY-MM-DD. Omit unless the user names a period."},
                    "date_to": {"type": "string", "description": "YYYY-MM-DD. Omit unless the user names a period."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "queue_stats",
            "description": tools.queue_stats.__doc__,
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# Guardrail: small models like to add date filters nobody asked for ("this year"), which silently empties results.
# Date arguments are only honoured when the question itself mentions a time period.
_TIME_WORDS = re.compile(
    r"\b(19|20)\d{2}\b|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b(today|yesterday|week|month|year|quarter|"
    r"since|between|before|after|last|this|past|recent|daily|weekly|monthly)\b|\d{1,2}[/-]\d{1,2}",
    re.I,
)
DATE_ARGS = ("date_from", "date_to")


def guard_arguments(question: str, args: dict) -> tuple[dict, list[str]]:
    if _TIME_WORDS.search(question):
        return args, []
    dropped = [k for k in DATE_ARGS if k in args]
    return {k: v for k, v in args.items() if k not in DATE_ARGS}, dropped


SYSTEM = (
    "You answer questions about receipts and invoices stored in DocFlow. Always use the tools to get facts; never guess "
    "numbers. Only pass date filters when the user explicitly asks about a period; otherwise leave them out. "
    "If a tool returns nothing, say so plainly. Report amounts exactly as the tools return them, without adding currency "
    "symbols the data does not contain. Today is {today}. "
    "Answer briefly and cite document ids when relevant."
)


def ask(
    session: Session, question: str, settings: Settings | None = None, client: httpx.Client | None = None, max_steps: int = 6
) -> dict:
    """Run the tool-calling loop. Returns the answer and a trace of every tool call (for auditing and tests)."""
    settings = settings or get_settings()
    client = client or httpx.Client(base_url=settings.ollama_url, timeout=settings.llm_timeout_s)
    messages = [
        {"role": "system", "content": SYSTEM.format(today=date.today().isoformat())},
        {"role": "user", "content": question},
    ]
    trace = []
    for _ in range(max_steps):
        resp = client.post(
            "/api/chat",
            json={
                "model": settings.model,
                "messages": messages,
                "tools": SCHEMAS,
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            },
        )
        resp.raise_for_status()
        msg = resp.json()["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return {"answer": msg.get("content", "").strip(), "tool_calls": trace}
        messages.append(msg)
        for call in calls:
            name, args = call["function"]["name"], call["function"].get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            args, dropped = guard_arguments(question, args)
            try:
                if name not in TOOLS:
                    raise ValueError(f"unknown tool {name}")
                result = TOOLS[name](session, **args)
            except Exception as exc:  # tool errors go back to the model, which can retry or explain
                result = {"error": str(exc)}
            trace.append({"tool": name, "arguments": args} | ({"guardrail_dropped": dropped} if dropped else {}))
            messages.append({"role": "tool", "content": json.dumps(result, default=str)[:6000], "tool_name": name})
    return {"answer": "I could not finish within the step limit.", "tool_calls": trace}


if __name__ == "__main__":
    init_db()
    with session_factory()() as s:
        out = ask(s, " ".join(sys.argv[1:]) or "How many documents are waiting for review?")
    print(out["answer"])
    for t in out["tool_calls"]:
        print("  tool:", t["tool"], t["arguments"])
