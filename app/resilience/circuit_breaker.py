"""Distributed Redis-backed CLOSED/OPEN/HALF_OPEN circuit breaker per (provider, model)."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import httpx
import redis.asyncio as aioredis
import structlog

from app.config import parse_provider_model
from app.schemas import CircuitStateInfo
from app.telemetry.metrics import record_circuit_trip, set_circuit_state_metric

logger = structlog.get_logger(__name__)


class ProviderCallError(Exception):
    """Normalized exception raised by mock or real LLM provider invocations."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str = "server_error",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


def is_circuit_tripping_error(exc: BaseException) -> bool:
    """Return True if an exception represents provider instability (timeouts, 429, 5xx, network).

    Client errors such as HTTP 400/401/403/404/422 must NOT trip circuit breakers.
    """
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, httpx.ConnectError, ConnectionError, OSError)):
        return True

    if isinstance(exc, ProviderCallError):
        if exc.error_type in ("timeout", "rate_limit", "server_error", "connection_error"):
            return True
        if exc.status_code is not None:
            return exc.status_code == 429 or exc.status_code >= 500
        return False

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code == 429 or status_code >= 500

    # Check common LiteLLM / OpenAI exception class names
    name = type(exc).__name__.lower()
    if any(k in name for k in ("badrequest", "authentication", "permission", "notfound", "unprocessable")):
        return False
    if any(k in name for k in ("ratelimit", "timeout", "serviceunavailable", "apiconnection", "internalserver")):
        return True

    return True


@dataclass
class _MemoryCircuitRecord:
    state: str = "CLOSED"
    opened_at: float = 0.0
    last_error: str | None = None
    failures: list[float] = field(default_factory=list)
    probe_in_flight: bool = False


class CircuitBreakerManager:
    """Manages distributed circuit breakers keyed by (provider, model)."""

    def __init__(
        self,
        *,
        redis_client: aioredis.Redis | None,
        failure_threshold: int = 5,
        window_seconds: int = 60,
        cooldown_seconds: int = 30,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.redis = redis_client
        self.failure_threshold = failure_threshold
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock or time.time
        self._memory: dict[str, _MemoryCircuitRecord] = {}
        self._known_models: set[str] = set()

    def _keys(self, full_model: str) -> tuple[str, str, str, str, str]:
        provider, model = parse_provider_model(full_model)
        base = f"cb:{provider}:{model}"
        return provider, model, f"{base}:state", f"{base}:failures", f"{base}:probe_lock"

    async def allow_request(self, full_model: str) -> tuple[bool, bool]:
        """Check whether a request may proceed.

        Returns (allowed, is_probe).
        """
        self._known_models.add(full_model)
        if self.redis is None:
            return self._allow_memory(full_model)
        return await self._allow_redis(full_model)

    async def record_success(self, full_model: str) -> None:
        """Record a successful invocation; closes HALF_OPEN circuits."""
        self._known_models.add(full_model)
        provider, model, state_key, fail_key, lock_key = self._keys(full_model)
        if self.redis is None:
            rec = self._memory.setdefault(full_model, _MemoryCircuitRecord())
            prev_state = rec.state
            rec.state = "CLOSED"
            rec.opened_at = 0.0
            rec.last_error = None
            rec.probe_in_flight = False
            if prev_state != "CLOSED":
                rec.failures.clear()
                logger.info("circuit_closed", provider=provider, model=model)
            set_circuit_state_metric(provider, model, "CLOSED")
            return

        current_state = await self.redis.hget(state_key, "state")
        pipe = self.redis.pipeline(transaction=True)
        pipe.hset(state_key, mapping={"state": "CLOSED", "opened_at": "0", "last_error": ""})
        pipe.delete(lock_key)
        if current_state in ("HALF_OPEN", "OPEN"):
            pipe.delete(fail_key)
            logger.info("circuit_closed", provider=provider, model=model)
        await pipe.execute()
        set_circuit_state_metric(provider, model, "CLOSED")

    async def record_failure(self, full_model: str, exc: BaseException) -> bool:
        """Record a failure if error is circuit-tripping. Returns True if circuit opened."""
        self._known_models.add(full_model)
        if not is_circuit_tripping_error(exc):
            return False

        now = self._clock()
        error_msg = f"{type(exc).__name__}: {exc}"[:300]
        if self.redis is None:
            return self._record_failure_memory(full_model, now, error_msg)
        return await self._record_failure_redis(full_model, now, error_msg)

    async def reset(self, full_model: str) -> CircuitStateInfo:
        """Manually reset a circuit breaker back to CLOSED."""
        self._known_models.add(full_model)
        provider, model, state_key, fail_key, lock_key = self._keys(full_model)
        if self.redis is None:
            self._memory[full_model] = _MemoryCircuitRecord()
        else:
            pipe = self.redis.pipeline(transaction=True)
            pipe.hset(state_key, mapping={"state": "CLOSED", "opened_at": "0", "last_error": ""})
            pipe.delete(fail_key, lock_key)
            await pipe.execute()
        set_circuit_state_metric(provider, model, "CLOSED")
        logger.info("circuit_manual_reset", provider=provider, model=model)
        return await self.get_status(full_model)

    async def trip(self, full_model: str, reason: str = "manual_admin_trip") -> CircuitStateInfo:
        """Manually open a circuit breaker (used for admin controls & chaos testing)."""
        self._known_models.add(full_model)
        now = self._clock()
        provider, model, state_key, _fail_key, lock_key = self._keys(full_model)
        if self.redis is None:
            rec = self._memory.setdefault(full_model, _MemoryCircuitRecord())
            rec.state = "OPEN"
            rec.opened_at = now
            rec.last_error = reason
            rec.probe_in_flight = False
        else:
            pipe = self.redis.pipeline(transaction=True)
            pipe.hset(
                state_key,
                mapping={"state": "OPEN", "opened_at": str(now), "last_error": reason},
            )
            pipe.delete(lock_key)
            await pipe.execute()
        record_circuit_trip(provider, model)
        logger.warning("circuit_manual_trip", provider=provider, model=model, reason=reason)
        return await self.get_status(full_model)

    async def get_status(self, full_model: str) -> CircuitStateInfo:
        """Inspect live circuit state and recent failure count."""
        self._known_models.add(full_model)
        now = self._clock()
        provider, model, state_key, fail_key, _lock_key = self._keys(full_model)

        if self.redis is None:
            rec = self._memory.setdefault(full_model, _MemoryCircuitRecord())
            rec.failures = [ts for ts in rec.failures if ts >= now - self.window_seconds]
            state = rec.state
            remaining = 0.0
            if state == "OPEN":
                elapsed = now - rec.opened_at
                if elapsed >= self.cooldown_seconds:
                    state = "HALF_OPEN"
                else:
                    remaining = max(0.0, self.cooldown_seconds - elapsed)
            return CircuitStateInfo(
                provider=provider,
                model=model,
                full_model=full_model,
                state=state,
                failure_count=len(rec.failures),
                failure_threshold=self.failure_threshold,
                window_seconds=self.window_seconds,
                cooldown_seconds=self.cooldown_seconds,
                cooldown_remaining_seconds=round(remaining, 2),
                last_error=rec.last_error or None,
            )

        data = await self.redis.hgetall(state_key)
        await self.redis.zremrangebyscore(fail_key, "-inf", now - self.window_seconds)
        failure_count = int(await self.redis.zcard(fail_key))
        state = data.get("state") or "CLOSED"
        opened_at = float(data.get("opened_at") or 0.0)
        last_error = data.get("last_error") or None
        remaining = 0.0
        if state == "OPEN":
            elapsed = now - opened_at
            if elapsed >= self.cooldown_seconds:
                state = "HALF_OPEN"
            else:
                remaining = max(0.0, self.cooldown_seconds - elapsed)

        return CircuitStateInfo(
            provider=provider,
            model=model,
            full_model=full_model,
            state=state,
            failure_count=failure_count,
            failure_threshold=self.failure_threshold,
            window_seconds=self.window_seconds,
            cooldown_seconds=self.cooldown_seconds,
            cooldown_remaining_seconds=round(remaining, 2),
            last_error=last_error,
        )

    async def get_all_statuses(self, models: Sequence[str] | None = None) -> list[CircuitStateInfo]:
        """Return CircuitStateInfo for all provided or previously seen models."""
        targets = list(dict.fromkeys([*(models or []), *sorted(self._known_models)]))
        return [await self.get_status(m) for m in targets]

    # --- In-memory implementation ---

    def _allow_memory(self, full_model: str) -> tuple[bool, bool]:
        now = self._clock()
        provider, model, *_ = self._keys(full_model)
        rec = self._memory.setdefault(full_model, _MemoryCircuitRecord())
        if rec.state == "CLOSED":
            return True, False
        if rec.state == "OPEN":
            if now - rec.opened_at < self.cooldown_seconds:
                return False, False
            rec.state = "HALF_OPEN"
            rec.probe_in_flight = True
            set_circuit_state_metric(provider, model, "HALF_OPEN")
            logger.info("circuit_half_open", provider=provider, model=model)
            return True, True
        if rec.state == "HALF_OPEN":
            if rec.probe_in_flight:
                return False, False
            rec.probe_in_flight = True
            return True, True
        return True, False

    def _record_failure_memory(self, full_model: str, now: float, error_msg: str) -> bool:
        provider, model, *_ = self._keys(full_model)
        rec = self._memory.setdefault(full_model, _MemoryCircuitRecord())
        rec.last_error = error_msg

        if rec.state == "HALF_OPEN":
            rec.state = "OPEN"
            rec.opened_at = now
            rec.probe_in_flight = False
            record_circuit_trip(provider, model)
            logger.warning("circuit_reopened", provider=provider, model=model, error=error_msg)
            return True

        cutoff = now - self.window_seconds
        rec.failures = [ts for ts in rec.failures if ts >= cutoff]
        rec.failures.append(now)

        if rec.state == "CLOSED" and len(rec.failures) >= self.failure_threshold:
            rec.state = "OPEN"
            rec.opened_at = now
            rec.probe_in_flight = False
            record_circuit_trip(provider, model)
            logger.warning(
                "circuit_opened",
                provider=provider,
                model=model,
                failures=len(rec.failures),
                error=error_msg,
            )
            return True
        return False

    # --- Redis implementation ---

    async def _allow_redis(self, full_model: str) -> tuple[bool, bool]:
        assert self.redis is not None
        now = self._clock()
        provider, model, state_key, _fail_key, lock_key = self._keys(full_model)
        data = await self.redis.hgetall(state_key)
        state = data.get("state") or "CLOSED"

        if state == "CLOSED":
            return True, False

        if state == "OPEN":
            opened_at = float(data.get("opened_at") or 0.0)
            if now - opened_at < self.cooldown_seconds:
                return False, False
            acquired = await self.redis.set(
                lock_key, "1", ex=max(5, self.cooldown_seconds), nx=True
            )
            if not acquired:
                return False, False
            await self.redis.hset(state_key, mapping={"state": "HALF_OPEN"})
            set_circuit_state_metric(provider, model, "HALF_OPEN")
            logger.info("circuit_half_open", provider=provider, model=model)
            return True, True

        if state == "HALF_OPEN":
            acquired = await self.redis.set(
                lock_key, "1", ex=max(5, self.cooldown_seconds), nx=True
            )
            if not acquired:
                return False, False
            return True, True

        return True, False

    async def _record_failure_redis(self, full_model: str, now: float, error_msg: str) -> bool:
        assert self.redis is not None
        provider, model, state_key, fail_key, lock_key = self._keys(full_model)
        state = (await self.redis.hget(state_key, "state")) or "CLOSED"

        if state == "HALF_OPEN":
            pipe = self.redis.pipeline(transaction=True)
            pipe.hset(
                state_key,
                mapping={"state": "OPEN", "opened_at": str(now), "last_error": error_msg},
            )
            pipe.delete(lock_key)
            await pipe.execute()
            record_circuit_trip(provider, model)
            logger.warning("circuit_reopened", provider=provider, model=model, error=error_msg)
            return True

        member = f"{now}:{uuid.uuid4().hex[:8]}"
        pipe = self.redis.pipeline(transaction=True)
        pipe.zadd(fail_key, {member: now})
        pipe.zremrangebyscore(fail_key, "-inf", now - self.window_seconds)
        pipe.zcard(fail_key)
        pipe.expire(fail_key, self.window_seconds * 2)
        results = await pipe.execute()
        failure_count = int(results[2])

        if state == "CLOSED" and failure_count >= self.failure_threshold:
            pipe2 = self.redis.pipeline(transaction=True)
            pipe2.hset(
                state_key,
                mapping={"state": "OPEN", "opened_at": str(now), "last_error": error_msg},
            )
            pipe2.delete(lock_key)
            await pipe2.execute()
            record_circuit_trip(provider, model)
            logger.warning(
                "circuit_opened",
                provider=provider,
                model=model,
                failures=failure_count,
                error=error_msg,
            )
            return True

        await self.redis.hset(state_key, "last_error", error_msg)
        return False
