"""Unit tests for token counting and USD pricing math."""

from __future__ import annotations

import pytest

from app.accounting.pricing import (
    compute_cost_usd,
    count_messages_tokens,
    count_tokens,
    get_model_pricing,
)
from app.schemas import ChatMessage


def test_pricing_table_known_models() -> None:
    fast = get_model_pricing("gpt-4o-mini")
    frontier = get_model_pricing("gpt-4o")
    local = get_model_pricing("ollama/llama3.2")

    assert fast.input_per_1m == 0.15
    assert fast.output_per_1m == 0.60
    assert frontier.input_per_1m == 2.50
    assert frontier.output_per_1m == 10.00
    assert local.input_per_1m == 0.0
    assert local.output_per_1m == 0.0


def test_compute_cost_usd_exact() -> None:
    # 1,000 prompt tokens + 500 completion tokens on gpt-4o:
    # (1000 / 1M) * 2.50 + (500 / 1M) * 10.00 = 0.0025 + 0.0050 = 0.0075
    cost_frontier = compute_cost_usd("gpt-4o", 1000, 500)
    assert cost_frontier == pytest.approx(0.0075, rel=1e-6)

    # Same tokens on gpt-4o-mini:
    # (1000 / 1M) * 0.15 + (500 / 1M) * 0.60 = 0.00015 + 0.00030 = 0.00045
    cost_fast = compute_cost_usd("gpt-4o-mini", 1000, 500)
    assert cost_fast == pytest.approx(0.00045, rel=1e-6)
    assert cost_frontier > cost_fast * 10


def test_token_counting() -> None:
    assert count_tokens("") == 0
    tokens = count_tokens("Hello world, this is a test of tiktoken counting.")
    assert tokens > 5

    msgs = [
        ChatMessage(role="system", content="You are concise."),
        ChatMessage(role="user", content="What is the capital of France?"),
    ]
    msg_tokens = count_messages_tokens(msgs, "gpt-4o-mini")
    assert msg_tokens > tokens
