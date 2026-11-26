"""Unit tests for cosine similarity math and Redis/in-memory semantic cache isolation."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.cache.embeddings import cosine_similarity, get_embedding_service
from app.cache.semantic_cache import CachedCompletion, SemanticCache
from app.schemas import ChatMessage


def test_cosine_similarity_math() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    d = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

    assert cosine_similarity(a, b) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(a, c) == pytest.approx(0.0, abs=1e-6)
    assert cosine_similarity(a, d) == pytest.approx(-1.0, abs=1e-6)


@pytest.mark.asyncio
async def test_semantic_cache_hit_miss_and_isolation() -> None:
    emb = get_embedding_service("BAAI/bge-small-en-v1.5")
    emb.warmup()
    cache = SemanticCache(
        redis_client=None,
        embedding_service=emb,
        similarity_threshold=0.90,
        ttl_seconds=3600,
    )
    await cache.initialize_index()

    sys_a = ChatMessage(role="system", content="You are a concise assistant.")
    original = [sys_a, ChatMessage(role="user", content="What does HTTP 429 status code mean?")]
    await cache.store(
        messages=original,
        completion=CachedCompletion(
            content="HTTP 429 means Too Many Requests.",
            model="gpt-4o-mini",
            prompt_tokens=15,
            completion_tokens=8,
            created_at=time.time(),
        ),
    )

    # Paraphrase with same system prompt should HIT
    paraphrase = [sys_a, ChatMessage(role="user", content="Explain the meaning of HTTP status code 429.")]
    hit_res = await cache.lookup(messages=paraphrase)
    assert hit_res.hit is True
    assert hit_res.similarity is not None and hit_res.similarity >= 0.90
    assert hit_res.entry is not None
    assert "429" in hit_res.entry.content

    # Distinct prompt should MISS
    distinct = [sys_a, ChatMessage(role="user", content="What is the boiling point of water at sea level?")]
    miss_res = await cache.lookup(messages=distinct)
    assert miss_res.hit is False

    # Identical user prompt with DIFFERENT system prompt should MISS (cache isolation)
    sys_b = ChatMessage(role="system", content="Respond strictly in Haiku format.")
    isolated = [sys_b, ChatMessage(role="user", content="What does HTTP 429 status code mean?")]
    isolated_res = await cache.lookup(messages=isolated)
    assert isolated_res.hit is False

    # Flush removes entries
    flushed = await cache.flush()
    assert flushed == 1
    after_flush = await cache.lookup(messages=paraphrase)
    assert after_flush.hit is False
