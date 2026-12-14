"""DocFlow as an MCP server, so any MCP client (desktop assistants, IDE agents) can query and approve documents.

python -m docflow.mcp_server          # stdio transport
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from . import tools
from .db import init_db, session_factory

mcp = MCPServer("docflow", instructions="Query and approve receipts and invoices processed by DocFlow.")
READ_ONLY = ToolAnnotations(readOnlyHint=True)


def _run(fn, **kwargs):
    with session_factory()() as session:
        return fn(session, **kwargs)


@mcp.tool(annotations=READ_ONLY)
def search_documents(
    query: str | None = None, status: str | None = None, date_from: str | None = None, date_to: str | None = None, limit: int = 20
) -> list[dict]:
    """Find receipts/invoices by merchant or text, status (auto_approved, needs_review, approved, rejected) and date range."""
    return _run(tools.search_documents, query=query, status=status, date_from=date_from, date_to=date_to, limit=limit)


@mcp.tool(annotations=READ_ONLY)
def document_details(document_id: str) -> dict:
    """Extracted fields, validation issues and review history for one document."""
    return _run(tools.document_details, document_id=document_id)


@mcp.tool(annotations=READ_ONLY)
def review_queue(limit: int = 20) -> list[dict]:
    """Documents waiting for human review, oldest first, with the reasons they were flagged."""
    return _run(tools.review_queue, limit=limit)


@mcp.tool(annotations=READ_ONLY)
def spend_summary(group_by: str = "merchant", date_from: str | None = None, date_to: str | None = None) -> list[dict]:
    """Approved spend grouped by 'merchant' or 'month'."""
    return _run(tools.spend_summary, group_by=group_by, date_from=date_from, date_to=date_to)


@mcp.tool(annotations=READ_ONLY)
def queue_stats() -> dict:
    """Document counts per status and the straight-through (auto-approved) rate."""
    return _run(tools.queue_stats)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def approve_document(document_id: str, reviewer: str, note: str | None = None) -> dict:
    """Approve a document that is waiting for review. Recorded in the audit trail under the reviewer's name."""
    return _run(tools.approve_document, document_id=document_id, reviewer=reviewer, note=note)


def main() -> None:
    init_db()
    mcp.run()


if __name__ == "__main__":
    main()
