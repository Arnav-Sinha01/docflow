"""All runtime settings come from environment variables (or a .env file), never from code."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCFLOW_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./docflow.db"  # e.g. postgresql+psycopg://docflow:docflow@localhost:5432/docflow
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    ft_model: str = "docflow-receipts-0.5b"  # fine-tuned small model, see finetune/README.md
    ft_ollama_url: str | None = None  # defaults to ollama_url
    # "cascade" (rules, then the 3B on failure), "cascade-ft" (rules, fine-tuned model, then the 3B), "ft", "llm", "rules"
    extractor: str = "cascade"
    llm_timeout_s: float = 120.0
    llm_max_attempts: int = 2
    # 1.0 = off. Ollama's default (1.1) discourages repeating a number that is printed twice, such as subtotal = total.
    llm_repeat_penalty: float | None = 1.0
    max_upload_mb: float = 15.0
    storage_dir: str | None = None  # keep each uploaded file here, named by its SHA-256, so a reviewer can see it
    webhook_url: str | None = None  # n8n (or any) webhook notified on review / approval events
    webhook_secret: str | None = None  # HMAC-SHA256 signature in X-DocFlow-Signature
    amount_tolerance: float = 0.005  # relative tolerance for arithmetic checks, on top of a 1-unit rounding allowance


@lru_cache
def get_settings() -> Settings:
    return Settings()
