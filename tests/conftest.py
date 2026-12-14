"""Every test runs on a throwaway database. SQLite by default; set DOCFLOW_TEST_DATABASE_URL to run on PostgreSQL (CI does)."""

import json
import os

import httpx
import pytest

from docflow.config import get_settings
from docflow.db import Base, get_engine


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    url = os.environ.get("DOCFLOW_TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setenv("DOCFLOW_DATABASE_URL", url)
    monkeypatch.setenv("DOCFLOW_EXTRACTOR", "rules")
    monkeypatch.setenv("DOCFLOW_OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens: LLM tests inject a mock transport
    monkeypatch.delenv("DOCFLOW_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DOCFLOW_API_KEY", raising=False)
    get_settings.cache_clear()
    get_engine.cache_clear()
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)
    engine.dispose()
    get_engine.cache_clear()
    get_settings.cache_clear()


@pytest.fixture
def session():
    from docflow.db import session_factory

    with session_factory()() as s:
        yield s


def ollama_reply(content=None, tool_calls=None, status=200):
    message = {"role": "assistant", "content": json.dumps(content) if isinstance(content, dict) else (content or "")}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return httpx.Response(status, json={"message": message})


@pytest.fixture
def scripted_ollama():
    """Returns (client, requests). Feed replies via client.replies (a list consumed in order)."""
    requests = []
    replies = []

    def handler(request: httpx.Request):
        requests.append(json.loads(request.content))
        return replies.pop(0)

    client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    client.replies = replies
    return client, requests
