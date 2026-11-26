"""Unit tests verifying Redis-backed SemanticCache and CircuitBreakerManager codepaths."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from redis.exceptions import ResponseError

from app.cache.embeddings import cosine_similarity, get_embedding_service
from app.cache.semantic_cache import CachedCompletion, SemanticCache
from app.resilience.circuit_breaker import CircuitBreakerManager, ProviderCallError
from app.schemas import ChatMessage


class _FakePipeline:
    def __init__(self, redis: _FakeAsyncRedis) -> None:
        self._redis = redis
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def hset(self, key: str, *args: Any, **kwargs: Any) -> _FakePipeline:
        self._ops.append(("hset", (key, *args), kwargs))
        return self

    def expire(self, key: str, ttl: int) -> _FakePipeline:
        self._ops.append(("expire", (key, ttl), {}))
        return self

    def delete(self, *keys: str) -> _FakePipeline:
        self._ops.append(("delete", keys, {}))
        return self

    def zadd(self, key: str, mapping: dict[str, float]) -> _FakePipeline:
        self._ops.append(("zadd", (key, mapping), {}))
        return self

    def zremrangebyscore(self, key: str, min_s: Any, max_s: Any) -> _FakePipeline:
        self._ops.append(("zremrangebyscore", (key, min_s, max_s), {}))
        return self

    def zcard(self, key: str) -> _FakePipeline:
        self._ops.append(("zcard", (key,), {}))
        return self

    async def execute(self) -> list[Any]:
        results = []
        for method, args, kwargs in self._ops:
            fn = getattr(self._redis, method)
            results.append(await fn(*args, **kwargs))
        self._ops.clear()
        return results


class _FakeFT:
    def __init__(self, redis: _FakeAsyncRedis, index_name: str) -> None:
        self._redis = redis
        self._index_name = index_name

    async def info(self) -> dict[str, Any]:
        if self._index_name not in self._redis.indexes:
            raise ResponseError("Unknown index name")
        return {"index_name": self._index_name}

    async def create_index(self, fields: Any, definition: Any) -> str:
        self._redis.indexes[self._index_name] = {"fields": fields, "definition": definition}
        return "OK"

    async def search(self, query: Any, query_params: dict[str, Any]) -> Any:
        query_vec = np.frombuffer(query_params["query_vec"], dtype=np.float32)
        docs = []
        for key, mapping in self._redis.hashes.items():
            if not key.startswith("semcache:"):
                continue
            stored_vec = np.frombuffer(mapping["vector"], dtype=np.float32)
            dist = 1.0 - cosine_similarity(query_vec, stored_vec)
            docs.append(
                SimpleNamespace(
                    id=key,
                    payload=mapping["payload"],
                    vector_distance=str(dist),
                )
            )
        docs.sort(key=lambda d: float(d.vector_distance))
        return SimpleNamespace(docs=docs[:1])


class _FakeAsyncRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, Any]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.strings: dict[str, str] = {}
        self.indexes: dict[str, Any] = {}

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        return _FakePipeline(self)

    def ft(self, index_name: str) -> _FakeFT:
        return _FakeFT(self, index_name)

    async def hset(self, key: str, *args: Any, mapping: dict[str, Any] | None = None) -> int:
        target = self.hashes.setdefault(key, {})
        if mapping is not None:
            target.update(mapping)
        elif len(args) == 2:
            target[args[0]] = args[1]
        return 1

    async def hget(self, key: str, field: str) -> Any:
        return self.hashes.get(key, {}).get(field)

    async def hgetall(self, key: str) -> dict[str, Any]:
        return dict(self.hashes.get(key, {}))

    async def expire(self, key: str, ttl: int) -> bool:
        return True

    async def delete(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if k in self.hashes:
                del self.hashes[k]
                removed += 1
            if k in self.zsets:
                del self.zsets[k]
                removed += 1
            if k in self.strings:
                del self.strings[k]
                removed += 1
        return removed

    async def scan(self, cursor: int = 0, match: str = "*", count: int = 100) -> tuple[int, list[str]]:
        prefix = match.rstrip("*")
        matched = [k for k in list(self.hashes.keys()) if k.startswith(prefix)]
        return 0, matched

    async def set(self, key: str, val: str, ex: int | None = None, nx: bool = False) -> bool:
        if nx and key in self.strings:
            return False
        self.strings[key] = val
        return True

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        zset = self.zsets.setdefault(key, {})
        zset.update(mapping)
        return len(mapping)

    async def zremrangebyscore(self, key: str, min_s: Any, max_s: Any) -> int:
        zset = self.zsets.get(key, {})
        cutoff = float(max_s)
        to_del = [m for m, sc in zset.items() if sc <= cutoff]
        for m in to_del:
            del zset[m]
        return len(to_del)

    async def zcard(self, key: str) -> int:
        return len(self.zsets.get(key, {}))


@pytest.mark.asyncio
async def test_redis_semantic_cache_index_store_lookup_flush() -> None:
    fake_redis = _FakeAsyncRedis()
    emb = get_embedding_service("BAAI/bge-small-en-v1.5")
    emb.warmup()
    cache = SemanticCache(
        redis_client=fake_redis,  # type: ignore[arg-type]
        embedding_service=emb,
        similarity_threshold=0.90,
    )
    await cache.initialize_index()
    assert "idx:semantic_cache" in fake_redis.indexes
    # Idempotent second call
    await cache.initialize_index()

    msgs = [ChatMessage(role="user", content="What does HTTP 429 mean?")]
    await cache.store(
        messages=msgs,
        completion=CachedCompletion(
            content="HTTP 429 means rate limit exceeded.",
            model="gpt-4o-mini",
            prompt_tokens=10,
            completion_tokens=7,
            created_at=time.time(),
        ),
    )

    hit = await cache.lookup(
        messages=[ChatMessage(role="user", content="Explain what HTTP status code 429 means.")]
    )
    assert hit.hit is True
    assert hit.entry is not None
    assert "429" in hit.entry.content

    flushed = await cache.flush()
    assert flushed == 1
    assert json.loads(json.dumps({"ok": True}))["ok"] is True


@pytest.mark.asyncio
async def test_redis_circuit_breaker_transitions() -> None:
    fake_redis = _FakeAsyncRedis()
    now = [2000.0]
    cb = CircuitBreakerManager(
        redis_client=fake_redis,  # type: ignore[arg-type]
        failure_threshold=2,
        window_seconds=60,
        cooldown_seconds=30,
        clock=lambda: now[0],
    )
    err = ProviderCallError("503", status_code=503, error_type="server_error")
    assert await cb.record_failure("gpt-4o", err) is False
    assert await cb.record_failure("gpt-4o", err) is True
    assert (await cb.get_status("gpt-4o")).state == "OPEN"

    allowed, _ = await cb.allow_request("gpt-4o")
    assert allowed is False

    now[0] += 31.0
    allowed_probe, is_probe = await cb.allow_request("gpt-4o")
    assert allowed_probe is True and is_probe is True
    # Concurrent second replica probe is blocked by NX lock
    allowed_second, _ = await cb.allow_request("gpt-4o")
    assert allowed_second is False

    await cb.record_success("gpt-4o")
    assert (await cb.get_status("gpt-4o")).state == "CLOSED"
