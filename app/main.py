"""FastAPI application factory, lifespan wiring, and observability middleware."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import redis.asyncio as aioredis
import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.accounting.ledger import AccountingLedger
from app.api.admin import router as admin_router
from app.api.completions import router as completions_router
from app.cache.embeddings import get_embedding_service
from app.cache.semantic_cache import SemanticCache
from app.config import GatewaySettings, get_settings
from app.providers.mock_provider import MockProvider
from app.resilience.circuit_breaker import CircuitBreakerManager
from app.resilience.executor import ResilientExecutor
from app.routing.classifier import ComplexityClassifier
from app.routing.router import IntelligentRouter
from app.telemetry.tracing import attach_otlp_exporter, configure_logging, configure_tracing

logger = structlog.get_logger(__name__)


async def _connect_redis(settings: GatewaySettings) -> aioredis.Redis | None:
    """Connect to Redis Stack or fall back to in-memory stores if permitted."""
    client = aioredis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=1.5,
        socket_timeout=2.5,
    )
    try:
        await client.ping()
        logger.info("redis_connected", redis_url=settings.redis_url)
        return client
    except Exception as exc:
        await client.aclose()
        if not settings.redis_allow_in_memory_fallback:
            raise RuntimeError(
                f"Failed to connect to Redis at {settings.redis_url}: {exc}"
            ) from exc
        logger.warning(
            "redis_unavailable_using_in_memory_fallback",
            redis_url=settings.redis_url,
            error=str(exc),
        )
        return None


def create_app(settings_override: GatewaySettings | None = None) -> FastAPI:
    """Create and configure the AI Gateway FastAPI application."""
    settings = settings_override or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        attach_otlp_exporter(getattr(app_instance.state, "tracer_provider", None), settings)
        redis_client = await _connect_redis(settings)

        embedding_service = get_embedding_service(settings.embedding_model)
        embedding_service.warmup()

        classifier = ComplexityClassifier(
            embedding_service=embedding_service,
            threshold=settings.router_complexity_threshold,
        )
        classifier.warmup()

        router_svc = IntelligentRouter(settings=settings, classifier=classifier)

        semantic_cache = SemanticCache(
            redis_client=redis_client,
            embedding_service=embedding_service,
            index_name=settings.cache_index_name,
            key_prefix=settings.cache_key_prefix,
            embedding_dim=settings.embedding_dim,
            similarity_threshold=settings.cache_similarity_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        await semantic_cache.initialize_index()

        circuit_breaker = CircuitBreakerManager(
            redis_client=redis_client,
            failure_threshold=settings.circuit_failure_threshold,
            window_seconds=settings.circuit_window_seconds,
            cooldown_seconds=settings.circuit_cooldown_seconds,
        )

        mock_provider = MockProvider(
            chaos_rate=settings.gateway_mock_chaos_rate,
            latency_scale=settings.gateway_mock_latency_scale,
        )

        executor = ResilientExecutor(
            settings=settings,
            circuit_breaker=circuit_breaker,
            mock_provider=mock_provider,
        )

        ledger = AccountingLedger(db_path=settings.sqlite_db_path)
        await ledger.initialize()

        app_instance.state.settings = settings
        app_instance.state.redis_client = redis_client
        app_instance.state.embedding_service = embedding_service
        app_instance.state.classifier = classifier
        app_instance.state.router = router_svc
        app_instance.state.semantic_cache = semantic_cache
        app_instance.state.circuit_breaker = circuit_breaker
        app_instance.state.mock_provider = mock_provider
        app_instance.state.executor = executor
        app_instance.state.ledger = ledger

        logger.info(
            "ai_gateway_started",
            version=__version__,
            mock_mode=settings.gateway_mock_mode,
            redis_backend=semantic_cache.backend_name,
            fast_model=settings.fast_model,
            frontier_model=settings.frontier_model,
        )

        try:
            yield
        finally:
            await ledger.close()
            if redis_client is not None:
                await redis_client.aclose()
            tracer_provider = getattr(app_instance.state, "tracer_provider", None)
            if tracer_provider is not None and getattr(tracer_provider, "_gateway_otlp_attached", False):
                with suppress(Exception):
                    tracer_provider.force_flush(timeout_millis=500)
            logger.info("ai_gateway_stopped")

    application = FastAPI(
        title="Production AI Gateway",
        description=(
            "OpenAI-compatible AI Gateway with intelligent complexity routing, "
            "Redis HNSW semantic caching, distributed circuit breakers, and OpenTelemetry observability."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def access_log_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0
        if request.url.path != "/metrics":
            logger.info(
                "http_request",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=round(duration_ms, 2),
                gateway_request_id=response.headers.get("X-Gateway-Request-Id"),
            )
        return response

    application.state.tracer_provider = configure_tracing(application, settings)
    application.include_router(completions_router)
    application.include_router(admin_router)
    return application


app = create_app()
