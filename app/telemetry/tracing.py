"""OpenTelemetry tracing and structlog JSON logging with trace_id correlation."""

from __future__ import annotations

import contextlib
import logging
import uuid
from typing import Any

import structlog
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from app.config import GatewaySettings

_TRACING_CONFIGURED = False


def _inject_otel_trace_context(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    span = trace.get_current_span()
    ctx = span.get_span_context() if span else None
    if ctx and ctx.is_valid:
        event_dict["trace_id"] = format(ctx.trace_id, "032x")
        event_dict["span_id"] = format(ctx.span_id, "016x")
    else:
        event_dict.setdefault("trace_id", "0" * 32)
    return event_dict


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog to emit JSON logs enriched with OpenTelemetry trace_id."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(level=numeric_level, format="%(message)s")

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _inject_otel_trace_context,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def configure_tracing(app: FastAPI, settings: GatewaySettings) -> TracerProvider | None:
    """Initialize OpenTelemetry TracerProvider and FastAPI/Redis instrumentations."""
    global _TRACING_CONFIGURED
    if not _TRACING_CONFIGURED:
        resource = Resource(attributes={SERVICE_NAME: settings.otel_service_name})
        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)
        with contextlib.suppress(Exception):
            RedisInstrumentor().instrument(tracer_provider=provider)
        _TRACING_CONFIGURED = True
    else:
        current = trace.get_tracer_provider()
        provider = current if isinstance(current, TracerProvider) else TracerProvider()

    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    return provider


def attach_otlp_exporter(provider: TracerProvider | None, settings: GatewaySettings) -> None:
    """Attach OTLP gRPC exporter during app lifespan if enabled."""
    if provider is None or not settings.otel_enabled or not settings.otel_exporter_otlp_endpoint:
        return
    if getattr(provider, "_gateway_otlp_attached", False):
        return
    exporter = OTLPSpanExporter(
        endpoint=settings.otel_exporter_otlp_endpoint,
        insecure=True,
        timeout=2,
    )
    provider.add_span_processor(
        BatchSpanProcessor(
            exporter,
            export_timeout_millis=1500,
            schedule_delay_millis=1000,
        )
    )
    provider._gateway_otlp_attached = True


def get_tracer() -> trace.Tracer:
    """Return the gateway OpenTelemetry tracer."""
    return trace.get_tracer("ai-gateway")


def get_current_trace_id() -> str:
    """Return the active 32-char hex trace_id or generate a fallback hex ID."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span else None
    if ctx and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return uuid.uuid4().hex
