"""Environment-driven configuration for the Production AI Gateway."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GatewaySettings(BaseSettings):
    """Pydantic settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Server
    gateway_host: str = Field(default="0.0.0.0")
    gateway_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    # Mock & Chaos Mode
    gateway_mock_mode: bool = Field(default=True)
    gateway_mock_chaos_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    gateway_mock_latency_scale: float = Field(default=1.0, ge=0.0, le=10.0)

    # Redis Stack
    redis_url: str = Field(default="redis://localhost:6379/0")
    redis_allow_in_memory_fallback: bool = Field(default=True)

    # Accounting Ledger
    sqlite_db_path: str = Field(default="data/gateway_ledger.db")

    # Model Tiers & Fallbacks
    fast_model: str = Field(default="gpt-4o-mini")
    fast_fallback_models: str = Field(default="gemini/gemini-2.5-flash,ollama/llama3.2")
    frontier_model: str = Field(default="gpt-4o")
    frontier_fallback_models: str = Field(
        default="anthropic/claude-3-5-sonnet-20241022,gpt-4o-mini"
    )
    router_complexity_threshold: float = Field(default=0.48, ge=0.0, le=1.0)

    # Semantic Cache
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dim: int = Field(default=384, ge=1)
    cache_similarity_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_max_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    cache_index_name: str = Field(default="idx:semantic_cache")
    cache_key_prefix: str = Field(default="semcache:")

    # Circuit Breaker & Execution
    circuit_failure_threshold: int = Field(default=5, ge=1)
    circuit_window_seconds: int = Field(default=60, ge=1)
    circuit_cooldown_seconds: int = Field(default=30, ge=1)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries_per_model: int = Field(default=1, ge=0, le=5)

    # OpenTelemetry
    otel_enabled: bool = Field(default=True)
    otel_service_name: str = Field(default="ai-gateway")
    otel_exporter_otlp_endpoint: str = Field(default="http://localhost:4317")

    # Dashboard / External
    gateway_url: str = Field(default="http://localhost:8000")

    @property
    def fast_chain(self) -> list[str]:
        """Ordered model list for Tier 1 (fast/cheap) with fallbacks."""
        fallbacks = [m.strip() for m in self.fast_fallback_models.split(",") if m.strip()]
        return _dedupe_preserving_order([self.fast_model, *fallbacks])

    @property
    def frontier_chain(self) -> list[str]:
        """Ordered model list for Tier 2 (frontier) with fallbacks."""
        fallbacks = [m.strip() for m in self.frontier_fallback_models.split(",") if m.strip()]
        return _dedupe_preserving_order([self.frontier_model, *fallbacks])

    def chain_for_tier(self, tier: Literal["fast", "frontier"]) -> list[str]:
        """Return the ordered model chain for the requested tier."""
        return self.fast_chain if tier == "fast" else self.frontier_chain

    def all_configured_models(self) -> list[str]:
        """Return all unique configured primary and fallback models."""
        return _dedupe_preserving_order([*self.fast_chain, *self.frontier_chain])


def _dedupe_preserving_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def parse_provider_model(model_name: str) -> tuple[str, str]:
    """Split a LiteLLM model identifier into (provider, model)."""
    if "/" in model_name:
        provider, model = model_name.split("/", 1)
        return provider.strip().lower(), model.strip()

    lower = model_name.lower()
    if lower.startswith(("gpt-", "o1", "o3", "o4", "text-embedding")):
        return "openai", model_name
    if lower.startswith("claude-"):
        return "anthropic", model_name
    if lower.startswith("gemini-"):
        return "gemini", model_name
    return "openai", model_name


@lru_cache(maxsize=1)
def get_settings() -> GatewaySettings:
    """Return cached GatewaySettings instance."""
    return GatewaySettings()
