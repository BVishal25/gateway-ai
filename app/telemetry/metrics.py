"""Prometheus metrics definitions and recording helpers."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

GATEWAY_REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total chat completion requests processed by the AI Gateway",
    ["tier", "model", "cache_status", "status"],
)

GATEWAY_REQUEST_LATENCY_SECONDS = Histogram(
    "gateway_request_latency_seconds",
    "End-to-end AI Gateway request latency in seconds",
    ["tier", "cache_status"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

GATEWAY_COST_USD_TOTAL = Counter(
    "gateway_cost_usd_total",
    "Cumulative USD spend across routed LLM completions",
    ["tier", "model"],
)

GATEWAY_SAVED_COST_USD_TOTAL = Counter(
    "gateway_saved_cost_usd_total",
    "Cumulative USD cost saved via semantic caching and intelligent tier routing",
    ["reason"],
)

GATEWAY_TOKENS_TOTAL = Counter(
    "gateway_tokens_total",
    "Total tokens processed by model and token type",
    ["model", "token_type"],
)

GATEWAY_CACHE_EVENTS_TOTAL = Counter(
    "gateway_cache_events_total",
    "Semantic cache outcomes (HIT, MISS, BYPASS)",
    ["status"],
)

GATEWAY_CIRCUIT_STATE = Gauge(
    "gateway_circuit_state",
    "Circuit breaker state (0=CLOSED, 1=HALF_OPEN, 2=OPEN)",
    ["provider", "model"],
)

GATEWAY_CIRCUIT_TRIPS_TOTAL = Counter(
    "gateway_circuit_trips_total",
    "Number of times a circuit breaker transitioned to OPEN",
    ["provider", "model"],
)

GATEWAY_FALLBACKS_TOTAL = Counter(
    "gateway_fallbacks_total",
    "Number of model fallbacks triggered",
    ["tier", "from_model", "to_model"],
)

_STATE_TO_NUM = {"CLOSED": 0.0, "HALF_OPEN": 1.0, "OPEN": 2.0}


def record_request_metrics(
    *,
    tier: str,
    model: str,
    cache_status: str,
    status: str,
    latency_seconds: float,
    cost_usd: float,
    saved_cost_usd: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    """Update Prometheus request, latency, cost, and token metrics."""
    GATEWAY_REQUESTS_TOTAL.labels(
        tier=tier,
        model=model,
        cache_status=cache_status,
        status=status,
    ).inc()
    GATEWAY_REQUEST_LATENCY_SECONDS.labels(
        tier=tier,
        cache_status=cache_status,
    ).observe(max(0.0, latency_seconds))
    GATEWAY_CACHE_EVENTS_TOTAL.labels(status=cache_status).inc()

    if cost_usd > 0:
        GATEWAY_COST_USD_TOTAL.labels(tier=tier, model=model).inc(cost_usd)
    if saved_cost_usd > 0:
        reason = "cache_hit" if cache_status == "HIT" else "tier_routing"
        GATEWAY_SAVED_COST_USD_TOTAL.labels(reason=reason).inc(saved_cost_usd)

    if prompt_tokens > 0:
        GATEWAY_TOKENS_TOTAL.labels(model=model, token_type="prompt").inc(prompt_tokens)
    if completion_tokens > 0:
        GATEWAY_TOKENS_TOTAL.labels(model=model, token_type="completion").inc(completion_tokens)


def set_circuit_state_metric(provider: str, model: str, state: str) -> None:
    """Update the Prometheus gauge for a provider/model circuit state."""
    GATEWAY_CIRCUIT_STATE.labels(provider=provider, model=model).set(
        _STATE_TO_NUM.get(state, 0.0)
    )


def record_circuit_trip(provider: str, model: str) -> None:
    """Increment the circuit trip counter and set gauge to OPEN."""
    GATEWAY_CIRCUIT_TRIPS_TOTAL.labels(provider=provider, model=model).inc()
    set_circuit_state_metric(provider, model, "OPEN")


def record_fallback(tier: str, from_model: str, to_model: str) -> None:
    """Increment fallback counter."""
    GATEWAY_FALLBACKS_TOTAL.labels(
        tier=tier,
        from_model=from_model,
        to_model=to_model,
    ).inc()


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Serialize Prometheus metrics for the /metrics endpoint."""
    return generate_latest(), CONTENT_TYPE_LATEST
