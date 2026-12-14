"""The n8n workflow ships as JSON; keep it importable and in sync with the API it calls."""

import json
import re
from pathlib import Path

from docflow.api import app

WF = json.loads((Path(__file__).resolve().parent.parent / "n8n" / "docflow-review-alerts.json").read_text(encoding="utf-8"))


def test_connections_reference_real_nodes():
    names = {n["name"] for n in WF["nodes"]}
    assert len(names) == len(WF["nodes"])
    for src, outputs in WF["connections"].items():
        assert src in names
        for branch in outputs["main"]:
            assert all(edge["node"] in names for edge in branch)


def test_every_node_is_reachable_from_a_trigger():
    triggers = {n["name"] for n in WF["nodes"] if n["type"].endswith(("webhook", "scheduleTrigger"))}
    reached, frontier = set(triggers), list(triggers)
    while frontier:
        for branch in WF["connections"].get(frontier.pop(), {}).get("main", []):
            for edge in branch:
                if edge["node"] not in reached:
                    reached.add(edge["node"])
                    frontier.append(edge["node"])
    assert reached == {n["name"] for n in WF["nodes"]}


def test_api_paths_used_by_the_workflow_exist():
    routes = set(app.openapi()["paths"])
    used = set()
    for n in WF["nodes"]:
        url = n["parameters"].get("url", "")
        if "DOCFLOW_API_URL" in url:
            path = url.split("}}", 1)[1]
            used.add(re.sub(r"\{\{.*?\}\}", "{doc_id}", path))
    assert used and used <= routes


def test_signature_check_matches_server_scheme():
    code = next(n for n in WF["nodes"] if n["name"] == "Verify signature")["parameters"]["jsCode"]
    assert "'sha256=' + crypto.createHmac('sha256'" in code and "x-docflow-signature" in code
    assert "timingSafeEqual" in code
