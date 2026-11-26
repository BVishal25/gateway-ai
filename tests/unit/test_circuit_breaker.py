"""Unit tests for the distributed circuit breaker state machine."""

from __future__ import annotations

import pytest

from app.resilience.circuit_breaker import CircuitBreakerManager, ProviderCallError


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_circuit_breaker_full_lifecycle() -> None:
    clock = FakeClock()
    cb = CircuitBreakerManager(
        redis_client=None,
        failure_threshold=3,
        window_seconds=60,
        cooldown_seconds=30,
        clock=clock,
    )
    model = "gpt-4o"

    # Initially CLOSED
    allowed, is_probe = await cb.allow_request(model)
    assert allowed is True and is_probe is False
    assert (await cb.get_status(model)).state == "CLOSED"

    # Two failures keep circuit CLOSED
    err = ProviderCallError("rate limit", status_code=429, error_type="rate_limit")
    assert await cb.record_failure(model, err) is False
    assert await cb.record_failure(model, err) is False
    assert (await cb.get_status(model)).state == "CLOSED"

    # Third failure inside window trips to OPEN
    assert await cb.record_failure(model, err) is True
    status = await cb.get_status(model)
    assert status.state == "OPEN"
    assert status.cooldown_remaining_seconds == pytest.approx(30.0, abs=0.1)

    # Requests short-circuit while OPEN
    allowed, _ = await cb.allow_request(model)
    assert allowed is False

    # Advance past cooldown -> HALF_OPEN allows a single probe
    clock.advance(31.0)
    allowed_probe, is_probe = await cb.allow_request(model)
    assert allowed_probe is True and is_probe is True

    # Concurrent second request while probe is in flight is blocked
    allowed_second, _ = await cb.allow_request(model)
    assert allowed_second is False

    # Probe failure re-opens circuit immediately
    assert await cb.record_failure(model, err) is True
    assert (await cb.get_status(model)).state == "OPEN"

    # Advance past cooldown again, probe succeeds -> CLOSED
    clock.advance(31.0)
    allowed_probe2, is_probe2 = await cb.allow_request(model)
    assert allowed_probe2 is True and is_probe2 is True
    await cb.record_success(model)
    final_status = await cb.get_status(model)
    assert final_status.state == "CLOSED"
    assert final_status.failure_count == 0


@pytest.mark.asyncio
async def test_client_400_error_does_not_trip_circuit() -> None:
    clock = FakeClock()
    cb = CircuitBreakerManager(
        redis_client=None,
        failure_threshold=2,
        window_seconds=60,
        cooldown_seconds=30,
        clock=clock,
    )
    bad_req = ProviderCallError("invalid schema", status_code=400, error_type="bad_request")
    for _ in range(5):
        tripped = await cb.record_failure("gpt-4o", bad_req)
        assert tripped is False
    status = await cb.get_status("gpt-4o")
    assert status.state == "CLOSED"
    assert status.failure_count == 0


@pytest.mark.asyncio
async def test_sliding_window_expires_old_failures() -> None:
    clock = FakeClock()
    cb = CircuitBreakerManager(
        redis_client=None,
        failure_threshold=3,
        window_seconds=60,
        cooldown_seconds=30,
        clock=clock,
    )
    err = ProviderCallError("timeout", status_code=504, error_type="timeout")
    await cb.record_failure("gpt-4o-mini", err)
    await cb.record_failure("gpt-4o-mini", err)
    clock.advance(65.0)  # Previous 2 failures expire outside 60s window
    tripped = await cb.record_failure("gpt-4o-mini", err)
    assert tripped is False
    status = await cb.get_status("gpt-4o-mini")
    assert status.state == "CLOSED"
    assert status.failure_count == 1


@pytest.mark.asyncio
async def test_manual_trip_and_reset() -> None:
    cb = CircuitBreakerManager(redis_client=None, failure_threshold=5)
    tripped = await cb.trip("gpt-4o")
    assert tripped.state == "OPEN"
    allowed, _ = await cb.allow_request("gpt-4o")
    assert allowed is False

    reset_info = await cb.reset("gpt-4o")
    assert reset_info.state == "CLOSED"
    allowed_after, _ = await cb.allow_request("gpt-4o")
    assert allowed_after is True
