"""OpenAI-compatible request/response schemas and Gateway admin schemas."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def extract_text_content(content: str | list[dict[str, Any]] | None) -> str:
    """Normalize OpenAI message content (string or multimodal content blocks) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


class ChatMessage(BaseModel):
    """Single message in an OpenAI chat completion conversation."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = ""
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request payload."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(default="auto")
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    stream: bool = Field(default=False)
    stream_options: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    user: str | None = None


class UsageInfo(BaseModel):
    """Token accounting summary."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ResponseMessage(BaseModel):
    """Assistant reply message."""

    role: Literal["assistant"] = "assistant"
    content: str | None = ""
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionChoice(BaseModel):
    """Single completion choice."""

    index: int = 0
    message: ResponseMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible non-streaming completion response."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo


class DeltaMessage(BaseModel):
    """Streaming SSE delta payload."""

    role: Literal["assistant"] | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    """Single streaming chunk choice."""

    index: int = 0
    delta: DeltaMessage
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    """OpenAI-compatible SSE streaming chunk."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: UsageInfo | None = None


# --- Admin & Telemetry Schemas ---


class HealthResponse(BaseModel):
    """Gateway healthcheck response."""

    status: Literal["ok", "degraded"]
    mock_mode: bool
    redis_backend: Literal["redis", "in_memory"]
    redis_connected: bool
    sqlite_connected: bool
    embedding_model: str
    chaos_rate: float


class CircuitStateInfo(BaseModel):
    """Live state of a single (provider, model) circuit breaker."""

    provider: str
    model: str
    full_model: str
    state: Literal["CLOSED", "OPEN", "HALF_OPEN"]
    failure_count: int
    failure_threshold: int
    window_seconds: int
    cooldown_seconds: int
    cooldown_remaining_seconds: float
    last_error: str | None = None


class CircuitsResponse(BaseModel):
    """Collection of all configured circuit breakers."""

    circuits: list[CircuitStateInfo]


class CircuitActionResponse(BaseModel):
    """Result of resetting or manually tripping a circuit."""

    status: str
    circuit: CircuitStateInfo


class CacheFlushResponse(BaseModel):
    """Result of flushing the semantic cache."""

    flushed_entries: int
    index_name: str


class LedgerEntry(BaseModel):
    """Single request record persisted in the SQLite accounting ledger."""

    id: int | None = None
    request_id: str
    trace_id: str
    timestamp: str
    route_tier: str
    model_used: str
    provider: str
    cache_status: Literal["HIT", "MISS", "BYPASS"]
    cache_similarity: float | None = None
    routing_score: float
    routing_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    saved_cost_usd: float
    latency_ms: float
    fallback_triggered: bool
    fallback_count: int
    status: Literal["success", "error"]
    error_message: str | None = None


class StatsResponse(BaseModel):
    """Aggregated gateway telemetry and cost savings summary."""

    total_requests: int
    successful_requests: int
    failed_requests: int
    cache_hits: int
    cache_misses: int
    cache_bypasses: int
    cache_hit_rate: float
    fast_tier_requests: int
    frontier_tier_requests: int
    fallback_requests: int
    total_cost_usd: float
    total_saved_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float


class ChaosConfigRequest(BaseModel):
    """Request body to dynamically update mock-mode chaos failure rate."""

    chaos_rate: float = Field(ge=0.0, le=1.0)


class ChaosConfigResponse(BaseModel):
    """Current mock-mode chaos configuration."""

    mock_mode: bool
    chaos_rate: float
