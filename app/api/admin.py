"""Admin, health, circuit-breaker control, ledger stats, and Prometheus metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.config import parse_provider_model
from app.schemas import (
    CacheFlushResponse,
    ChaosConfigRequest,
    ChaosConfigResponse,
    CircuitActionResponse,
    CircuitsResponse,
    HealthResponse,
    LedgerEntry,
    StatsResponse,
)
from app.telemetry.metrics import render_prometheus_metrics

router = APIRouter(tags=["admin"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Return live gateway dependency and mode status."""
    state = request.app.state
    redis_client = state.redis_client
    redis_connected = False
    if redis_client is not None:
        try:
            await redis_client.ping()
            redis_connected = True
        except Exception:
            redis_connected = False

    sqlite_connected = state.ledger.is_connected()
    backend = "redis" if redis_client is not None else "in_memory"
    status = "ok" if sqlite_connected and (redis_connected or backend == "in_memory") else "degraded"

    return HealthResponse(
        status=status,
        mock_mode=state.settings.gateway_mock_mode,
        redis_backend=backend,
        redis_connected=redis_connected,
        sqlite_connected=sqlite_connected,
        embedding_model=state.settings.embedding_model,
        chaos_rate=state.mock_provider.chaos_rate,
    )


@router.get("/metrics")
async def prometheus_metrics() -> Response:
    """Expose Prometheus scrape endpoint."""
    payload, content_type = render_prometheus_metrics()
    return Response(content=payload, media_type=content_type)


@router.get("/admin/circuits", response_model=CircuitsResponse)
async def list_circuits(request: Request) -> CircuitsResponse:
    """List live circuit breaker state for every configured provider/model."""
    state = request.app.state
    models = state.settings.all_configured_models()
    circuits = await state.circuit_breaker.get_all_statuses(models)
    return CircuitsResponse(circuits=circuits)


@router.post("/admin/circuits/reset")
async def reset_circuits(
    request: Request,
    model: str | None = Query(default=None, description="Full model name; resets all if omitted"),
) -> dict[str, object]:
    """Reset one or all circuit breakers back to CLOSED."""
    state = request.app.state
    targets = [model] if model else state.settings.all_configured_models()
    results = [await state.circuit_breaker.reset(m) for m in targets]
    return {"status": "reset", "circuits": [c.model_dump() for c in results]}


@router.post("/admin/circuits/{provider}/{model_name}/reset", response_model=CircuitActionResponse)
async def reset_single_circuit(
    provider: str,
    model_name: str,
    request: Request,
) -> CircuitActionResponse:
    """Reset a specific (provider, model) circuit breaker to CLOSED."""
    full_model = _resolve_full_model(request, provider, model_name)
    circuit = await request.app.state.circuit_breaker.reset(full_model)
    return CircuitActionResponse(status="reset", circuit=circuit)


@router.post("/admin/circuits/{provider}/{model_name}/trip", response_model=CircuitActionResponse)
async def trip_single_circuit(
    provider: str,
    model_name: str,
    request: Request,
) -> CircuitActionResponse:
    """Manually trip a specific (provider, model) circuit breaker to OPEN for chaos testing."""
    full_model = _resolve_full_model(request, provider, model_name)
    circuit = await request.app.state.circuit_breaker.trip(full_model)
    return CircuitActionResponse(status="tripped", circuit=circuit)


@router.get("/admin/stats", response_model=StatsResponse)
async def get_stats(request: Request) -> StatsResponse:
    """Return aggregated request, cache, tier, and cost-savings statistics."""
    await request.app.state.ledger.flush()
    return await request.app.state.ledger.get_stats()


@router.get("/admin/ledger", response_model=list[LedgerEntry])
async def get_ledger(
    request: Request,
    limit: int = Query(default=100, ge=1, le=2000),
) -> list[LedgerEntry]:
    """Return recent per-request accounting ledger records."""
    await request.app.state.ledger.flush()
    return await request.app.state.ledger.get_recent_entries(limit=limit)


@router.post("/admin/cache/flush", response_model=CacheFlushResponse)
async def flush_cache(request: Request) -> CacheFlushResponse:
    """Flush all entries from the semantic cache."""
    deleted = await request.app.state.semantic_cache.flush()
    return CacheFlushResponse(
        flushed_entries=deleted,
        index_name=request.app.state.semantic_cache.index_name,
    )


@router.get("/admin/chaos", response_model=ChaosConfigResponse)
async def get_chaos_config(request: Request) -> ChaosConfigResponse:
    """Inspect current mock-mode chaos injection rate."""
    state = request.app.state
    return ChaosConfigResponse(
        mock_mode=state.settings.gateway_mock_mode,
        chaos_rate=state.mock_provider.chaos_rate,
    )


@router.post("/admin/chaos", response_model=ChaosConfigResponse)
async def set_chaos_config(
    payload: ChaosConfigRequest,
    request: Request,
) -> ChaosConfigResponse:
    """Dynamically update mock-mode chaos failure rate."""
    state = request.app.state
    if not state.settings.gateway_mock_mode:
        raise HTTPException(
            status_code=400,
            detail="Chaos configuration can only be modified when GATEWAY_MOCK_MODE=true.",
        )
    state.mock_provider.chaos_rate = payload.chaos_rate
    return ChaosConfigResponse(
        mock_mode=True,
        chaos_rate=state.mock_provider.chaos_rate,
    )


def _resolve_full_model(request: Request, provider: str, model_name: str) -> str:
    """Match (provider, model_name) against configured models, preserving prefix format."""
    target_provider = provider.strip().lower()
    target_model = model_name.strip()
    for configured in request.app.state.settings.all_configured_models():
        p, m = parse_provider_model(configured)
        if p == target_provider and m == target_model:
            return configured
    return f"{target_provider}/{target_model}"
