"""Redis Stack HNSW semantic cache with system-prompt isolation, TTL, and in-memory fallback."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import redis.asyncio as aioredis
import structlog
from redis.commands.search.field import NumericField, TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from app.cache.embeddings import EmbeddingService, cosine_similarity, normalize_vector
from app.schemas import ChatMessage, extract_text_content

logger = structlog.get_logger(__name__)


@dataclass
class CachedCompletion:
    """Payload stored in the semantic cache."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    created_at: float


@dataclass
class CacheLookupResult:
    """Result of a semantic cache lookup."""

    hit: bool
    similarity: float | None = None
    entry: CachedCompletion | None = None
    cache_key: str | None = None


def compute_system_prompt_hash(messages: Sequence[ChatMessage]) -> str:
    """Hash system/developer instructions for cache isolation."""
    sys_parts = [
        f"{m.role}:{extract_text_content(m.content).strip()}"
        for m in messages
        if m.role in ("system", "developer")
    ]
    joined = "\n".join(sys_parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


def build_cache_query_text(messages: Sequence[ChatMessage]) -> tuple[str, int]:
    """Build normalized non-system conversation text and turn count for embedding."""
    non_system = [m for m in messages if m.role not in ("system", "developer")]
    if len(non_system) == 1 and non_system[0].role == "user":
        return extract_text_content(non_system[0].content).strip(), 1
    lines = [
        f"{m.role}: {extract_text_content(m.content).strip()}"
        for m in non_system
    ]
    return "\n".join(lines), len(non_system)


class SemanticCache:
    """Vector similarity cache backed by Redis Stack RediSearch HNSW (or in-memory store)."""

    def __init__(
        self,
        *,
        redis_client: aioredis.Redis | None,
        embedding_service: EmbeddingService,
        index_name: str = "idx:semantic_cache",
        key_prefix: str = "semcache:",
        embedding_dim: int = 384,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
    ) -> None:
        self.redis = redis_client
        self.embeddings = embedding_service
        self.index_name = index_name
        self.key_prefix = key_prefix
        self.embedding_dim = embedding_dim
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds

        # In-memory fallback store used only when redis_client is None
        self._memory_entries: dict[str, dict[str, Any]] = {}

    @property
    def backend_name(self) -> str:
        """Return active backend identifier."""
        return "redis" if self.redis is not None else "in_memory"

    async def initialize_index(self) -> None:
        """Idempotently create the RediSearch HNSW cosine vector index."""
        if self.redis is None:
            logger.info("semantic_cache_initialized", backend="in_memory")
            return

        try:
            await self.redis.ft(self.index_name).info()
            logger.info("semantic_cache_index_exists", index_name=self.index_name)
            return
        except ResponseError:
            pass

        schema = (
            TagField("system_prompt_hash"),
            TagField("turn_count"),
            NumericField("created_at"),
            VectorField(
                "vector",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.embedding_dim,
                    "DISTANCE_METRIC": "COSINE",
                    "INITIAL_CAP": 1000,
                    "M": 16,
                    "EF_CONSTRUCTION": 200,
                },
            ),
        )
        definition = IndexDefinition(prefix=[self.key_prefix], index_type=IndexType.HASH)
        try:
            await self.redis.ft(self.index_name).create_index(
                fields=schema,
                definition=definition,
            )
            logger.info("semantic_cache_index_created", index_name=self.index_name)
        except ResponseError as exc:
            if "Index already exists" not in str(exc):
                raise

    async def lookup(
        self,
        *,
        messages: Sequence[ChatMessage],
        query_vector: np.ndarray | None = None,
    ) -> CacheLookupResult:
        """Search for a semantically equivalent cached completion."""
        sys_hash = compute_system_prompt_hash(messages)
        query_text, turn_count = build_cache_query_text(messages)
        if not query_text:
            return CacheLookupResult(hit=False)

        vec = (
            normalize_vector(query_vector)
            if query_vector is not None
            else await self.embeddings.embed(query_text)
        )

        if self.redis is None:
            return self._lookup_memory(sys_hash=sys_hash, turn_count=turn_count, vec=vec)
        return await self._lookup_redis(sys_hash=sys_hash, turn_count=turn_count, vec=vec)

    async def store(
        self,
        *,
        messages: Sequence[ChatMessage],
        completion: CachedCompletion,
        query_vector: np.ndarray | None = None,
    ) -> str:
        """Store a completion and its embedding vector in the semantic cache."""
        sys_hash = compute_system_prompt_hash(messages)
        query_text, turn_count = build_cache_query_text(messages)
        vec = (
            normalize_vector(query_vector)
            if query_vector is not None
            else await self.embeddings.embed(query_text)
        )
        key = f"{self.key_prefix}{uuid.uuid4().hex}"

        if self.redis is None:
            self._memory_entries[key] = {
                "system_prompt_hash": sys_hash,
                "turn_count": str(turn_count),
                "vector": vec,
                "payload": completion,
                "expires_at": time.time() + self.ttl_seconds,
            }
            return key

        payload_json = json.dumps(
            {
                "content": completion.content,
                "model": completion.model,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
                "created_at": completion.created_at,
            }
        )
        mapping = {
            "system_prompt_hash": sys_hash,
            "turn_count": str(turn_count),
            "created_at": str(completion.created_at),
            "payload": payload_json,
            "vector": vec.astype(np.float32).tobytes(),
        }
        pipe = self.redis.pipeline(transaction=True)
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, self.ttl_seconds)
        await pipe.execute()
        return key

    async def flush(self) -> int:
        """Delete all cached entries while preserving the RediSearch index."""
        if self.redis is None:
            count = len(self._memory_entries)
            self._memory_entries.clear()
            return count

        deleted = 0
        cursor = 0
        pattern = f"{self.key_prefix}*"
        while True:
            cursor, keys = await self.redis.scan(cursor=cursor, match=pattern, count=200)
            if keys:
                deleted += int(await self.redis.delete(*keys))
            if cursor == 0:
                break
        return deleted

    def _lookup_memory(
        self,
        *,
        sys_hash: str,
        turn_count: int,
        vec: np.ndarray,
    ) -> CacheLookupResult:
        now = time.time()
        expired_keys: list[str] = []
        best_sim = -1.0
        best_key: str | None = None
        best_payload: CachedCompletion | None = None
        turn_str = str(turn_count)

        for key, item in self._memory_entries.items():
            if item["expires_at"] <= now:
                expired_keys.append(key)
                continue
            if item["system_prompt_hash"] != sys_hash or item["turn_count"] != turn_str:
                continue
            sim = cosine_similarity(vec, item["vector"])
            if sim > best_sim:
                best_sim = sim
                best_key = key
                best_payload = item["payload"]

        for key in expired_keys:
            self._memory_entries.pop(key, None)

        if best_payload is not None and best_sim >= self.similarity_threshold:
            return CacheLookupResult(
                hit=True,
                similarity=round(best_sim, 6),
                entry=best_payload,
                cache_key=best_key,
            )
        return CacheLookupResult(
            hit=False,
            similarity=round(best_sim, 6) if best_sim >= 0 else None,
        )

    async def _lookup_redis(
        self,
        *,
        sys_hash: str,
        turn_count: int,
        vec: np.ndarray,
    ) -> CacheLookupResult:
        assert self.redis is not None
        filter_expr = f"(@system_prompt_hash:{{{sys_hash}}} @turn_count:{{{turn_count}}})"
        knn_query = (
            Query(f"{filter_expr}=>[KNN 1 @vector $query_vec AS vector_distance]")
            .sort_by("vector_distance")
            .return_fields("payload", "vector_distance")
            .paging(0, 1)
            .dialect(2)
        )
        res = await self.redis.ft(self.index_name).search(
            knn_query,
            query_params={"query_vec": vec.astype(np.float32).tobytes()},
        )
        if not res.docs:
            return CacheLookupResult(hit=False)

        doc = res.docs[0]
        distance = float(getattr(doc, "vector_distance", 2.0))
        similarity = 1.0 - distance
        if similarity < self.similarity_threshold:
            return CacheLookupResult(hit=False, similarity=round(similarity, 6))

        raw_payload = getattr(doc, "payload", None)
        if not raw_payload:
            return CacheLookupResult(hit=False)
        data = json.loads(raw_payload)
        entry = CachedCompletion(
            content=data["content"],
            model=data["model"],
            prompt_tokens=int(data["prompt_tokens"]),
            completion_tokens=int(data["completion_tokens"]),
            created_at=float(data["created_at"]),
        )
        return CacheLookupResult(
            hit=True,
            similarity=round(similarity, 6),
            entry=entry,
            cache_key=getattr(doc, "id", None),
        )
