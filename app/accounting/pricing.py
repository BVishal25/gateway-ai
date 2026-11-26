"""Versioned USD per-1M token pricing table and tiktoken token-counting helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from app.schemas import ChatMessage, extract_text_content

PRICING_VERSION = "2026-11-v1"


@dataclass(frozen=True)
class ModelPricing:
    """USD cost per 1,000,000 tokens for a specific model."""

    input_per_1m: float
    output_per_1m: float


# Versioned USD per-1M token pricing table.
MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    # Tier 1 (Fast / Cheap)
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gemini/gemini-2.5-flash": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gemini-2.5-flash": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "claude-3-5-haiku-20241022": ModelPricing(input_per_1m=0.80, output_per_1m=4.00),
    "anthropic/claude-3-5-haiku-20241022": ModelPricing(input_per_1m=0.80, output_per_1m=4.00),
    "ollama/llama3.2": ModelPricing(input_per_1m=0.00, output_per_1m=0.00),
    # Tier 2 (Frontier)
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4.1": ModelPricing(input_per_1m=2.00, output_per_1m=8.00),
    "anthropic/claude-3-5-sonnet-20241022": ModelPricing(input_per_1m=3.00, output_per_1m=15.00),
    "claude-3-5-sonnet-20241022": ModelPricing(input_per_1m=3.00, output_per_1m=15.00),
    "gemini/gemini-2.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-2.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=10.00),
}

DEFAULT_PRICING = ModelPricing(input_per_1m=2.50, output_per_1m=10.00)


def get_model_pricing(model: str) -> ModelPricing:
    """Resolve pricing for a model name (with or without provider prefix)."""
    normalized = model.strip().lower()
    if normalized in MODEL_PRICING_TABLE:
        return MODEL_PRICING_TABLE[normalized]
    if "/" in normalized:
        bare = normalized.split("/", 1)[1]
        if bare in MODEL_PRICING_TABLE:
            return MODEL_PRICING_TABLE[bare]
    for key, pricing in MODEL_PRICING_TABLE.items():
        if normalized.startswith(key):
            return pricing
    return DEFAULT_PRICING


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute exact USD cost for a completion call."""
    pricing = get_model_pricing(model)
    input_cost = (max(0, prompt_tokens) / 1_000_000.0) * pricing.input_per_1m
    output_cost = (max(0, completion_tokens) / 1_000_000.0) * pricing.output_per_1m
    return round(input_cost + output_cost, 8)


@lru_cache(maxsize=8)
def _get_encoding(model: str) -> tiktoken.Encoding:
    bare = model.split("/", 1)[-1] if "/" in model else model
    try:
        return tiktoken.encoding_for_model(bare)
    except KeyError:
        try:
            return tiktoken.get_encoding("o200k_base")
        except Exception:
            return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count BPE tokens in plain text using tiktoken."""
    if not text:
        return 0
    try:
        enc = _get_encoding(model)
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        # Defensive fallback (~4 chars per token) if tiktoken data is unavailable offline.
        return max(1, (len(text) + 3) // 4)


def count_messages_tokens(messages: Sequence[ChatMessage], model: str = "gpt-4o-mini") -> int:
    """Estimate prompt token count across chat messages (OpenAI chat framing overhead included)."""
    total = 3  # Every reply is primed with <|start|>assistant<|message|>
    for msg in messages:
        total += 4  # per-message framing
        total += count_tokens(msg.role, model)
        total += count_tokens(extract_text_content(msg.content), model)
        if msg.name:
            total += count_tokens(msg.name, model) + 1
    return total
