"""Central configuration via pydantic-settings. All env vars read once at startup."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Anthropic ──────────────────────────────────────────────────────────────
    anthropic_api_key: SecretStr = Field(..., description="Anthropic API key")
    orchestrator_model: str = Field(
        default="claude-opus-4-5", description="Model used by the root orchestrator"
    )
    subagent_model: str = Field(
        default="claude-sonnet-4-5", description="Model used by spawned subagents"
    )
    max_tokens: int = Field(default=8192, ge=256, le=32768)

    # ── Rate limiting ──────────────────────────────────────────────────────────
    anthropic_rpm: int = Field(default=50, description="Max requests/min to Anthropic")
    search_rpm: int = Field(default=20, description="Max requests/min to search APIs")
    scrape_rps: float = Field(default=2.0, description="Max requests/sec to scrapers")

    # ── Context management ─────────────────────────────────────────────────────
    context_token_budget: int = Field(
        default=180_000,
        description="Soft token ceiling before compaction kicks in",
    )
    summary_chunk_tokens: int = Field(
        default=4_000, description="Target tokens per summary chunk"
    )
    max_tool_calls_per_session: int = Field(
        default=150, description="Hard ceiling on tool calls per session"
    )

    # ── Observability ──────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    otel_endpoint: str | None = Field(
        default=None, description="OTLP gRPC endpoint; None disables export"
    )
    trace_sessions: bool = Field(default=True)

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379/0")

    # ── Search / scraping ─────────────────────────────────────────────────────
    brave_api_key: SecretStr | None = Field(default=None)
    serper_api_key: SecretStr | None = Field(default=None)
    user_agent: str = Field(
        default=(
            "Mozilla/5.0 (compatible; NexusResearchBot/1.0; "
            "+https://github.com/your-handle/nexus)"
        )
    )

    # ── Storage ────────────────────────────────────────────────────────────────
    artifact_dir: str = Field(default="artifacts")
    session_dir: str = Field(default=".nexus_sessions")

    @field_validator("context_token_budget")
    @classmethod
    def _budget_sane(cls, v: int) -> int:
        if v < 10_000:
            raise ValueError("context_token_budget must be at least 10 000")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton settings instance (cached after first call)."""
    return Settings()  # type: ignore[call-arg]
