"""Outbound events for automation tools (n8n, Zapier, Make, a Slack bot...): signed, retried, never blocking a request."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time

import httpx

from .config import Settings, get_settings

logger = logging.getLogger("docflow.webhooks")


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def emit(event: str, payload: dict, settings: Settings | None = None, attempts: int = 3) -> bool:
    """POST {event, data} to the configured webhook. Returns True on a 2xx response; logs and gives up after retries."""
    settings = settings or get_settings()
    if not settings.webhook_url:
        return False
    body = json.dumps({"event": event, "data": payload}, default=str).encode()
    headers = {"content-type": "application/json", "x-docflow-event": event}
    if settings.webhook_secret:
        headers["x-docflow-signature"] = sign(body, settings.webhook_secret)
    for attempt in range(1, attempts + 1):
        try:
            resp = httpx.post(settings.webhook_url, content=body, headers=headers, timeout=10)
            if resp.is_success:
                return True
            logger.warning("webhook %s answered %s (attempt %d)", event, resp.status_code, attempt)
        except httpx.HTTPError as exc:
            logger.warning("webhook %s failed: %s (attempt %d)", event, exc, attempt)
        time.sleep(0.5 * 2 ** (attempt - 1))
    return False
