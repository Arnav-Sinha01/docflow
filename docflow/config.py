"""All runtime settings come from environment variables (or a .env file), never from code."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCFLOW_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./docflow.db"  # e.g. postgresql+psycopg://docflow:docflow@localhost:5432/docflow
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    extractor: str = "cascade"  # "cascade" (rules, LLM only on failure), "llm" or "rules"
    llm_timeout_s: float = 120.0
    llm_max_attempts: int = 2
    max_upload_mb: float = 15.0
    webhook_url: str | None = None  # n8n (or any) webhook notified on review / approval events
    webhook_secret: str | None = None  # HMAC-SHA256 signature in X-DocFlow-Signature
    amount_tolerance: float = 0.005  # relative tolerance for arithmetic checks, on top of a 1-unit rounding allowance


@lru_cache
def get_settings() -> Settings:
    return Settings()
