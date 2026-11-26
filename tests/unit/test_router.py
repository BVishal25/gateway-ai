"""Unit tests for the two-stage complexity classifier and intelligent router."""

from __future__ import annotations

import pytest

from app.cache.embeddings import get_embedding_service
from app.config import GatewaySettings
from app.routing.classifier import ComplexityClassifier
from app.routing.router import IntelligentRouter
from app.schemas import ChatCompletionRequest, ChatMessage


@pytest.fixture(scope="module")
def router_instance() -> IntelligentRouter:
    settings = GatewaySettings(otel_enabled=False)
    emb = get_embedding_service(settings.embedding_model)
    emb.warmup()
    classifier = ComplexityClassifier(
        embedding_service=emb,
        threshold=settings.router_complexity_threshold,
    )
    classifier.warmup()
    return IntelligentRouter(settings=settings, classifier=classifier)


@pytest.mark.asyncio
async def test_simple_prompts_route_to_fast_tier(router_instance: IntelligentRouter) -> None:
    simple_prompts = [
        "Classify the sentiment of this review as Positive, Negative, or Neutral: The product is amazing and super fast!",
        "Extract the company names and email addresses from: Alice works at Acme Corp (alice@acme.io).",
        "Convert to JSON: name=Widget, price=19.99, in_stock=true",
        "What is the capital of France?",
    ]
    for prompt in simple_prompts:
        req = ChatCompletionRequest(messages=[ChatMessage(role="user", content=prompt)])
        decision = await router_instance.route(req)
        assert decision.tier == "fast", f"Expected fast tier for '{prompt}', got {decision.tier} (score={decision.classification.complexity_score}, reason={decision.classification.reason})"
        assert decision.model_chain[0] == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_complex_prompts_route_to_frontier_tier(router_instance: IntelligentRouter) -> None:
    complex_prompts = [
        "Debug this SQL query with a LEFT JOIN and GROUP BY that filters deleted records in the WHERE clause:\n```sql\nSELECT u.id, COUNT(o.id) FROM users u LEFT JOIN orders o ON o.user_id = u.id WHERE o.status = 'completed' GROUP BY u.id;\n```",
        "Fix the race condition and blocking I/O bug in this Python async function:\n```python\nasync def fetch(urls):\n    return [requests.get(u).text for u in urls]\n```",
        "Architect a multi-region distributed rate limiter and analyze CAP theorem trade-offs between Redis Cluster CRDTs and consensus-based coordination.",
        "Prove step-by-step why a binary heap supports O(n) build time and calculate the exact recurrence relation.",
    ]
    for prompt in complex_prompts:
        req = ChatCompletionRequest(messages=[ChatMessage(role="user", content=prompt)])
        decision = await router_instance.route(req)
        assert decision.tier == "frontier", f"Expected frontier tier for '{prompt}', got {decision.tier} (score={decision.classification.complexity_score}, reason={decision.classification.reason})"
        assert decision.model_chain[0] == "gpt-4o"


@pytest.mark.asyncio
async def test_header_override_pins_tier(router_instance: IntelligentRouter) -> None:
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="What is the capital of Japan?")]
    )
    forced_frontier = await router_instance.route(req, route_tier_header="frontier")
    assert forced_frontier.tier == "frontier"
    assert forced_frontier.overridden is True

    complex_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Architect a distributed cache with sharding.")]
    )
    forced_fast = await router_instance.route(complex_req, route_tier_header="fast")
    assert forced_fast.tier == "fast"
    assert forced_fast.overridden is True
