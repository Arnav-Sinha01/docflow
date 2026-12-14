import asyncio
import json

from docflow import mcp_server
from docflow.agent import ask
from docflow.config import get_settings
from docflow.samples import receipt_pdf
from docflow.service import process_document

from .conftest import ollama_reply


def call(name, **args):
    return [{"function": {"name": name, "arguments": args}}]


def test_agent_calls_tools_and_answers(session, scripted_ollama):
    process_document(session, receipt_pdf(), "a.pdf")
    client, sent = scripted_ollama
    client.replies += [
        ollama_reply(tool_calls=call("spend_summary", group_by="merchant")),
        ollama_reply("You spent 535.50 at Blue Tokai Cafe."),
    ]
    out = ask(session, "How much did we spend per merchant?", get_settings(), client)
    assert out["answer"] == "You spent 535.50 at Blue Tokai Cafe."
    assert out["tool_calls"] == [{"tool": "spend_summary", "arguments": {"group_by": "merchant"}}]
    tool_msg = sent[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])[0]["total"] == "535.50"
    assert {t["function"]["name"] for t in sent[0]["tools"]} >= {"search_documents", "spend_summary", "review_queue"}


def test_guardrail_drops_unrequested_date_filters(session, scripted_ollama):
    process_document(session, receipt_pdf(), "a.pdf")  # dated 2025
    client, sent = scripted_ollama
    client.replies += [
        ollama_reply(tool_calls=call("spend_summary", group_by="merchant", date_from="2026-01-01")),
        ollama_reply("ok"),
    ]
    out = ask(session, "How much did we spend at each merchant?", get_settings(), client)
    assert out["tool_calls"][0] == {
        "tool": "spend_summary",
        "arguments": {"group_by": "merchant"},
        "guardrail_dropped": ["date_from"],
    }
    assert json.loads(sent[1]["messages"][-1]["content"])[0]["total"] == "535.50"


def test_guardrail_keeps_dates_when_asked(session, scripted_ollama):
    client, _ = scripted_ollama
    client.replies += [
        ollama_reply(tool_calls=call("spend_summary", date_from="2025-04-01", date_to="2025-04-30")),
        ollama_reply("ok"),
    ]
    out = ask(session, "What did we spend in April 2025?", get_settings(), client)
    assert out["tool_calls"][0]["arguments"] == {"date_from": "2025-04-01", "date_to": "2025-04-30"}


def test_agent_survives_bad_tool_calls(session, scripted_ollama):
    client, sent = scripted_ollama
    client.replies += [
        ollama_reply(tool_calls=call("drop_tables")),
        ollama_reply(tool_calls=call("document_details", document_id="x")),
        ollama_reply("Sorry, I could not find it."),
    ]
    out = ask(session, "Show document x", get_settings(), client)
    assert "unknown tool" in sent[1]["messages"][-1]["content"] and "not found" in sent[2]["messages"][-1]["content"]
    assert out["answer"].startswith("Sorry")


def test_agent_step_limit(session, scripted_ollama):
    client, _ = scripted_ollama
    client.replies += [ollama_reply(tool_calls=call("queue_stats")) for _ in range(3)]
    assert "step limit" in ask(session, "loop", get_settings(), client, max_steps=3)["answer"]


def test_mcp_server_exposes_tools(session):
    doc, _ = process_document(session, receipt_pdf(number="X-1", mismatch=__import__("decimal").Decimal(7)), "b.pdf")
    tools = {t.name: t for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert set(tools) == {
        "search_documents",
        "document_details",
        "review_queue",
        "spend_summary",
        "queue_stats",
        "approve_document",
    }
    assert tools["spend_summary"].annotations.read_only_hint is True
    assert tools["approve_document"].annotations.read_only_hint is False
    result = asyncio.run(mcp_server.mcp.call_tool("queue_stats", {}))
    assert '"needs_review": 1' in result.content[0].text.replace("'", '"') or "needs_review" in str(result)
    assert mcp_server.review_queue()[0]["id"] == doc.id
    assert mcp_server.approve_document(doc.id, reviewer="mcp-user")["status"] == "approved"
    assert mcp_server.queue_stats()["approved"] == 1
