"""Application settings, loaded from environment variables (and `.env` locally).

Every model name and endpoint is configurable so that the triage model can be switched
between Gemini, llama.cpp and Magnitude without code changes.
"""

from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Gemini (Google AI Studio, free tier)
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash"  # investigator, drafter
    # Used instead of gemini_model when it is overloaded (503/504); see copilot/models.py.
    gemini_fallback_model: str | None = "gemini-3.5-flash-lite"
    gemini_bulk_model: str = "gemini-3.5-flash-lite"  # silver labels, memory summaries, judge
    gemini_timeout_s: int = Field(default=20, ge=1)  # per model call; see copilot/models.py

    # Triage model: "gemini/<model>" or an OpenAI-compatible local server
    triage_model: str = "gemini/gemini-3.5-flash-lite"
    triage_api_base: str | None = None
    # System prompt for the triage model (prompts/<name>.md): "triage_ft" with the fine-tuned
    # local model; the Gemini fallback always uses the full "triage" prompt.
    triage_prompt: Literal["triage", "triage_ft"] = "triage"
    mlflow_gateway_url: str | None = None

    # Data stores
    database_url: str = "postgresql+psycopg://copilot:copilot@localhost:5432/copilot"
    mcp_database_url: str = "postgresql+psycopg://copilot_ro:copilot_ro@localhost:5432/copilot"
    audit_database_url: str = (
        "postgresql+psycopg://copilot_audit:copilot_audit@localhost:5432/copilot"
    )
    qdrant_url: str = "http://localhost:6333"
    mcp_url: str = "http://localhost:8765/mcp"

    # MCP server (copilot-tools)
    mcp_host: str = "0.0.0.0"  # noqa: S104 - binds inside its container; Host header is checked
    mcp_port: int = 8765
    # Host headers accepted by the MCP server (DNS-rebinding protection); "mcp:*" is compose.
    mcp_allowed_hosts: list[str] = ["localhost:*", "127.0.0.1:*", "[::1]:*", "mcp:*"]
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    retrieval_prefetch_limit: int = Field(default=30, ge=1, le=200)
    retrieval_rrf_k: int = Field(default=2, ge=1)
    mlflow_tracking_uri: str = "http://localhost:5000"

    # Synthetic data is generated relative to a fixed date so every seed run is identical;
    # named queries treat this as "now".
    data_as_of: datetime = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Guardrails
    max_tool_calls: int = Field(default=6, ge=1)
    case_timeout_s: int = Field(default=60, ge=1)

    # Evals: Gemini response cache (evals/llm_cache.py); unset = no cache, every call is live.
    eval_cache_dir: Path | None = None
    # Spend guard: a process stops after this many uncached Gemini calls (free-tier quota).
    eval_max_uncached: int = Field(default=150, ge=0)
    # Live Gemini calls per minute in eval mode (free-tier per-minute limits; 0 = no pacing).
    eval_rpm: int = Field(default=10, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
