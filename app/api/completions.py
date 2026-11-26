"""OpenAI-compatible POST /v1/chat/completions endpoint (streaming & non-streaming)."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import structlog
from fastapi import APIRouter, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app.accounting.pricing import compute_cost_usd, count_tokens
from app.cache.semantic_cache import CachedCompletion
from app.config import parse_provider_model
from app.resilience.circuit_breaker import ProviderCallError
from app.resilience.executor import AllProvidersFailedError
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    DeltaMessage,
    LedgerEntry,
    ResponseMessage,
    UsageInfo,
)
from app.telemetry.metrics import record_request_metrics
from app.telemetry.tracing import get_current_trace_id, get_tracer

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["completions"])


def _build_gateway_headers(
    *,
    request_id: str,
    model_used: str,
    route_tier: str,
    cache_status: str,
    cost_usd: float,
    latency_ms: float,
    fallback_triggered: bool,
) -> dict[str, str]:
    return {
        "X-Gateway-Request-Id": request_id,
        "X-Gateway-Model-Used": model_used,
        "X-Gateway-Route-Tier": route_tier,
        "X-Gateway-Cache-Status": cache_status,
        "X-Gateway-Cost-USD": f"{cost_usd:.8f}",
        "X-Gateway-Latency-Ms": f"{latency_ms:.2f}",
        "X-Gateway-Fallback-Triggered": "true" if fallback_triggered else "false",
    }


def _is_cache_eligible(request: ChatCompletionRequest, bypass_header: str | None, max_temp: float) -> bool:
    if bypass_header and bypass_header.strip().lower() == "true":
        return False
    if request.temperature > max_temp:
        return False
    return not (request.tools or request.tool_choice)


def _utc_iso_now() -> str:
    return datetime.now(UTC).isoformat()


@router.post("/v1/chat/completions")
async def create_chat_completion(
    payload: ChatCompletionRequest,
    raw_request: Request,
    response: Response,
    x_route_tier: str | None = Header(default="auto", alias="X-Route-Tier"),
    x_bypass_cache: str | None = Header(default="false", alias="X-Bypass-Cache"),
    x_inject_fault: str | None = Header(default=None, alias="X-Inject-Fault"),
) -> Response:
    """OpenAI-compatible chat completions with routing, semantic cache, and circuit breakers."""
    start_perf = time.perf_counter()
    request_id = f"gw-{uuid.uuid4().hex[:20]}"
    trace_id = get_current_trace_id()
    tracer = get_tracer()

    state = raw_request.app.state
    settings = state.settings
    router_svc = state.router
    cache_svc = state.semantic_cache
    executor = state.executor
    ledger = state.ledger
    cb_manager = state.circuit_breaker

    inject_fault = x_inject_fault if settings.gateway_mock_mode else None

    # 1. Stage 1 & 2 Intelligent Complexity Routing
    with tracer.start_as_current_span("gateway.route_classify") as route_span:
        decision = await router_svc.route(payload, route_tier_header=x_route_tier)
        cls_res = decision.classification
        route_span.set_attribute("gateway.tier", decision.tier)
        route_span.set_attribute("gateway.complexity_score", cls_res.complexity_score)
        route_span.set_attribute("gateway.heuristic_score", cls_res.heuristic_score)
        route_span.set_attribute("gateway.semantic_score", cls_res.semantic_score)
        route_span.set_attribute("gateway.routing_reason", cls_res.reason)

    cache_eligible = _is_cache_eligible(payload, x_bypass_cache, settings.cache_max_temperature)
    cache_status = "BYPASS"
    cache_similarity: float | None = None

    # 2. Redis Semantic Cache Lookup
    if cache_eligible:
        with tracer.start_as_current_span("gateway.cache_lookup") as cache_span:
            lookup_res = await cache_svc.lookup(
                messages=payload.messages,
                query_vector=cls_res.prompt_vector,
            )
            cache_similarity = lookup_res.similarity
            cache_span.set_attribute("gateway.cache_hit", lookup_res.hit)
            if lookup_res.similarity is not None:
                cache_span.set_attribute("gateway.cache_similarity", lookup_res.similarity)

            if lookup_res.hit and lookup_res.entry is not None:
                cached = lookup_res.entry
                cache_status = "HIT"
                latency_ms = (time.perf_counter() - start_perf) * 1000.0
                saved_cost = compute_cost_usd(
                    cached.model, cached.prompt_tokens, cached.completion_tokens
                )
                headers = _build_gateway_headers(
                    request_id=request_id,
                    model_used=cached.model,
                    route_tier=decision.tier,
                    cache_status="HIT",
                    cost_usd=0.0,
                    latency_ms=latency_ms,
                    fallback_triggered=False,
                )
                provider, _ = parse_provider_model(cached.model)
                ledger.record_async(
                    LedgerEntry(
                        request_id=request_id,
                        trace_id=trace_id,
                        timestamp=_utc_iso_now(),
                        route_tier=decision.tier,
                        model_used=cached.model,
                        provider=provider,
                        cache_status="HIT",
                        cache_similarity=cache_similarity,
                        routing_score=cls_res.complexity_score,
                        routing_reason=cls_res.reason,
                        prompt_tokens=cached.prompt_tokens,
                        completion_tokens=cached.completion_tokens,
                        total_tokens=cached.prompt_tokens + cached.completion_tokens,
                        cost_usd=0.0,
                        saved_cost_usd=saved_cost,
                        latency_ms=round(latency_ms, 2),
                        fallback_triggered=False,
                        fallback_count=0,
                        status="success",
                    )
                )
                record_request_metrics(
                    tier=decision.tier,
                    model=cached.model,
                    cache_status="HIT",
                    status="success",
                    latency_seconds=latency_ms / 1000.0,
                    cost_usd=0.0,
                    saved_cost_usd=saved_cost,
                    prompt_tokens=cached.prompt_tokens,
                    completion_tokens=cached.completion_tokens,
                )

                if payload.stream:
                    return StreamingResponse(
                        _stream_cached_sse(
                            completion_id=f"chatcmpl-{request_id}",
                            model=cached.model,
                            content=cached.content,
                            usage=UsageInfo(
                                prompt_tokens=cached.prompt_tokens,
                                completion_tokens=cached.completion_tokens,
                                total_tokens=cached.prompt_tokens + cached.completion_tokens,
                            ),
                        ),
                        media_type="text/event-stream",
                        headers=headers,
                    )

                body = ChatCompletionResponse(
                    id=f"chatcmpl-{request_id}",
                    model=cached.model,
                    choices=[
                        ChatCompletionChoice(
                            index=0,
                            message=ResponseMessage(content=cached.content),
                            finish_reason="stop",
                        )
                    ],
                    usage=UsageInfo(
                        prompt_tokens=cached.prompt_tokens,
                        completion_tokens=cached.completion_tokens,
                        total_tokens=cached.prompt_tokens + cached.completion_tokens,
                    ),
                )
                return JSONResponse(content=body.model_dump(), headers=headers)

        cache_status = "MISS"

    # 3. Circuit Breaker Check + Resilient LLM Execution (Streaming vs Non-Streaming)
    with tracer.start_as_current_span("gateway.circuit_check") as cb_span:
        primary_model = decision.model_chain[0]
        primary_status = await cb_manager.get_status(primary_model)
        cb_span.set_attribute("gateway.primary_model", primary_model)
        cb_span.set_attribute("gateway.primary_circuit_state", primary_status.state)

    if payload.stream:
        return await _handle_streaming_miss(
            payload=payload,
            decision=decision,
            cache_status=cache_status,
            cache_eligible=cache_eligible,
            cache_similarity=cache_similarity,
            inject_fault=inject_fault,
            request_id=request_id,
            trace_id=trace_id,
            start_perf=start_perf,
            executor=executor,
            cache_svc=cache_svc,
            ledger=ledger,
        )

    try:
        with tracer.start_as_current_span("gateway.llm_invoke") as llm_span:
            exec_res = await executor.execute(
                request=payload,
                tier=decision.tier,
                model_chain=decision.model_chain,
                inject_fault=inject_fault,
            )
            cost_usd = compute_cost_usd(
                exec_res.model_used, exec_res.prompt_tokens, exec_res.completion_tokens
            )
            llm_span.set_attribute("llm.model", exec_res.model_used)
            llm_span.set_attribute("llm.tier", decision.tier)
            llm_span.set_attribute("llm.tokens.prompt", exec_res.prompt_tokens)
            llm_span.set_attribute("llm.tokens.completion", exec_res.completion_tokens)
            llm_span.set_attribute("llm.cost_usd", cost_usd)
            llm_span.set_attribute("gateway.fallback_count", exec_res.fallback_count)
    except ProviderCallError as client_exc:
        latency_ms = (time.perf_counter() - start_perf) * 1000.0
        _record_error(
            ledger=ledger,
            request_id=request_id,
            trace_id=trace_id,
            tier=decision.tier,
            model=decision.model_chain[0],
            cache_status=cache_status,
            routing_score=cls_res.complexity_score,
            routing_reason=cls_res.reason,
            latency_ms=latency_ms,
            error_message=str(client_exc),
        )
        raise HTTPException(
            status_code=client_exc.status_code or 400,
            detail={"error": str(client_exc), "request_id": request_id},
        ) from client_exc
    except AllProvidersFailedError as failed_exc:
        latency_ms = (time.perf_counter() - start_perf) * 1000.0
        _record_error(
            ledger=ledger,
            request_id=request_id,
            trace_id=trace_id,
            tier=decision.tier,
            model=decision.model_chain[-1],
            cache_status=cache_status,
            routing_score=cls_res.complexity_score,
            routing_reason=cls_res.reason,
            latency_ms=latency_ms,
            error_message="; ".join(failed_exc.errors),
            fallback_triggered=True,
            fallback_count=len(decision.model_chain),
        )
        headers = _build_gateway_headers(
            request_id=request_id,
            model_used="none",
            route_tier=decision.tier,
            cache_status=cache_status,
            cost_usd=0.0,
            latency_ms=latency_ms,
            fallback_triggered=True,
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": str(failed_exc),
                    "details": failed_exc.errors,
                    "request_id": request_id,
                }
            },
            headers=headers,
        )

    # 4. Semantic Cache Store
    if cache_eligible and exec_res.content:
        with tracer.start_as_current_span("gateway.cache_store"):
            await cache_svc.store(
                messages=payload.messages,
                completion=CachedCompletion(
                    content=exec_res.content,
                    model=exec_res.model_used,
                    prompt_tokens=exec_res.prompt_tokens,
                    completion_tokens=exec_res.completion_tokens,
                    created_at=time.time(),
                ),
                query_vector=cls_res.prompt_vector,
            )

    latency_ms = (time.perf_counter() - start_perf) * 1000.0
    provider, _ = parse_provider_model(exec_res.model_used)
    headers = _build_gateway_headers(
        request_id=request_id,
        model_used=exec_res.model_used,
        route_tier=decision.tier,
        cache_status=cache_status,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        fallback_triggered=exec_res.fallback_triggered,
    )

    ledger.record_async(
        LedgerEntry(
            request_id=request_id,
            trace_id=trace_id,
            timestamp=_utc_iso_now(),
            route_tier=decision.tier,
            model_used=exec_res.model_used,
            provider=provider,
            cache_status=cache_status,  # type: ignore[arg-type]
            cache_similarity=cache_similarity,
            routing_score=cls_res.complexity_score,
            routing_reason=cls_res.reason,
            prompt_tokens=exec_res.prompt_tokens,
            completion_tokens=exec_res.completion_tokens,
            total_tokens=exec_res.prompt_tokens + exec_res.completion_tokens,
            cost_usd=cost_usd,
            saved_cost_usd=0.0,
            latency_ms=round(latency_ms, 2),
            fallback_triggered=exec_res.fallback_triggered,
            fallback_count=exec_res.fallback_count,
            status="success",
        )
    )
    record_request_metrics(
        tier=decision.tier,
        model=exec_res.model_used,
        cache_status=cache_status,
        status="success",
        latency_seconds=latency_ms / 1000.0,
        cost_usd=cost_usd,
        saved_cost_usd=0.0,
        prompt_tokens=exec_res.prompt_tokens,
        completion_tokens=exec_res.completion_tokens,
    )

    body = ChatCompletionResponse(
        id=f"chatcmpl-{request_id}",
        model=exec_res.model_used,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ResponseMessage(content=exec_res.content),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=exec_res.prompt_tokens,
            completion_tokens=exec_res.completion_tokens,
            total_tokens=exec_res.prompt_tokens + exec_res.completion_tokens,
        ),
    )
    return JSONResponse(content=body.model_dump(), headers=headers)


async def _handle_streaming_miss(
    *,
    payload: ChatCompletionRequest,
    decision,
    cache_status: str,
    cache_eligible: bool,
    cache_similarity: float | None,
    inject_fault: str | None,
    request_id: str,
    trace_id: str,
    start_perf: float,
    executor,
    cache_svc,
    ledger,
) -> Response:
    cls_res = decision.classification
    tracer = get_tracer()

    try:
        session = await executor.start_stream(
            request=payload,
            tier=decision.tier,
            model_chain=decision.model_chain,
            inject_fault=inject_fault,
        )
    except ProviderCallError as client_exc:
        latency_ms = (time.perf_counter() - start_perf) * 1000.0
        _record_error(
            ledger=ledger,
            request_id=request_id,
            trace_id=trace_id,
            tier=decision.tier,
            model=decision.model_chain[0],
            cache_status=cache_status,
            routing_score=cls_res.complexity_score,
            routing_reason=cls_res.reason,
            latency_ms=latency_ms,
            error_message=str(client_exc),
        )
        raise HTTPException(
            status_code=client_exc.status_code or 400,
            detail={"error": str(client_exc), "request_id": request_id},
        ) from client_exc
    except AllProvidersFailedError as failed_exc:
        latency_ms = (time.perf_counter() - start_perf) * 1000.0
        _record_error(
            ledger=ledger,
            request_id=request_id,
            trace_id=trace_id,
            tier=decision.tier,
            model=decision.model_chain[-1],
            cache_status=cache_status,
            routing_score=cls_res.complexity_score,
            routing_reason=cls_res.reason,
            latency_ms=latency_ms,
            error_message="; ".join(failed_exc.errors),
            fallback_triggered=True,
            fallback_count=len(decision.model_chain),
        )
        headers = _build_gateway_headers(
            request_id=request_id,
            model_used="none",
            route_tier=decision.tier,
            cache_status=cache_status,
            cost_usd=0.0,
            latency_ms=latency_ms,
            fallback_triggered=True,
        )
        return JSONResponse(
            status_code=503,
            content={"error": {"message": str(failed_exc), "details": failed_exc.errors}},
            headers=headers,
        )

    ttft_ms = (time.perf_counter() - start_perf) * 1000.0
    headers = _build_gateway_headers(
        request_id=request_id,
        model_used=session.model_used,
        route_tier=decision.tier,
        cache_status=cache_status,
        cost_usd=0.0,
        latency_ms=ttft_ms,
        fallback_triggered=session.fallback_triggered,
    )

    completion_id = f"chatcmpl-{request_id}"
    created_ts = int(time.time())

    async def _sse_generator() -> AsyncIterator[str]:
        collected: list[str] = []
        stream_status = "success"
        err_msg: str | None = None
        with tracer.start_as_current_span("gateway.llm_invoke") as llm_span:
            llm_span.set_attribute("llm.model", session.model_used)
            llm_span.set_attribute("llm.tier", decision.tier)
            llm_span.set_attribute("gateway.fallback_count", session.fallback_count)
            try:
                first = ChatCompletionChunk(
                    id=completion_id,
                    created=created_ts,
                    model=session.model_used,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=DeltaMessage(role="assistant"),
                            finish_reason=None,
                        )
                    ],
                )
                yield f"data: {first.model_dump_json(exclude_none=True)}\n\n"

                async for piece in session.chunks:
                    collected.append(piece)
                    chunk = ChatCompletionChunk(
                        id=completion_id,
                        created=created_ts,
                        model=session.model_used,
                        choices=[
                            ChatCompletionChunkChoice(
                                index=0,
                                delta=DeltaMessage(content=piece),
                                finish_reason=None,
                            )
                        ],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

                full_text = "".join(collected)
                completion_tokens = count_tokens(full_text, session.model_used)
                usage = UsageInfo(
                    prompt_tokens=session.prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=session.prompt_tokens + completion_tokens,
                )
                final_chunk = ChatCompletionChunk(
                    id=completion_id,
                    created=created_ts,
                    model=session.model_used,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=DeltaMessage(),
                            finish_reason="stop",
                        )
                    ],
                    usage=usage,
                )
                yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                stream_status = "error"
                err_msg = str(exc)
                logger.error("streaming_error", error=err_msg, request_id=request_id)
                raise
            finally:
                full_text = "".join(collected)
                completion_tokens = count_tokens(full_text, session.model_used)
                cost_usd = compute_cost_usd(
                    session.model_used, session.prompt_tokens, completion_tokens
                )
                total_latency_ms = (time.perf_counter() - start_perf) * 1000.0
                llm_span.set_attribute("llm.tokens.prompt", session.prompt_tokens)
                llm_span.set_attribute("llm.tokens.completion", completion_tokens)
                llm_span.set_attribute("llm.cost_usd", cost_usd)

                if stream_status == "success" and cache_eligible and full_text:
                    with tracer.start_as_current_span("gateway.cache_store"):
                        await cache_svc.store(
                            messages=payload.messages,
                            completion=CachedCompletion(
                                content=full_text,
                                model=session.model_used,
                                prompt_tokens=session.prompt_tokens,
                                completion_tokens=completion_tokens,
                                created_at=time.time(),
                            ),
                            query_vector=cls_res.prompt_vector,
                        )

                provider, _ = parse_provider_model(session.model_used)
                ledger.record_async(
                    LedgerEntry(
                        request_id=request_id,
                        trace_id=trace_id,
                        timestamp=_utc_iso_now(),
                        route_tier=decision.tier,
                        model_used=session.model_used,
                        provider=provider,
                        cache_status=cache_status,  # type: ignore[arg-type]
                        cache_similarity=cache_similarity,
                        routing_score=cls_res.complexity_score,
                        routing_reason=cls_res.reason,
                        prompt_tokens=session.prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=session.prompt_tokens + completion_tokens,
                        cost_usd=cost_usd,
                        saved_cost_usd=0.0,
                        latency_ms=round(total_latency_ms, 2),
                        fallback_triggered=session.fallback_triggered,
                        fallback_count=session.fallback_count,
                        status=stream_status,  # type: ignore[arg-type]
                        error_message=err_msg,
                    )
                )
                record_request_metrics(
                    tier=decision.tier,
                    model=session.model_used,
                    cache_status=cache_status,
                    status=stream_status,
                    latency_seconds=total_latency_ms / 1000.0,
                    cost_usd=cost_usd,
                    saved_cost_usd=0.0,
                    prompt_tokens=session.prompt_tokens,
                    completion_tokens=completion_tokens,
                )

    return StreamingResponse(_sse_generator(), media_type="text/event-stream", headers=headers)


async def _stream_cached_sse(
    *,
    completion_id: str,
    model: str,
    content: str,
    usage: UsageInfo,
) -> AsyncIterator[str]:
    created_ts = int(time.time())
    first = ChatCompletionChunk(
        id=completion_id,
        created=created_ts,
        model=model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=DeltaMessage(role="assistant"),
                finish_reason=None,
            )
        ],
    )
    yield f"data: {first.model_dump_json(exclude_none=True)}\n\n"

    content_chunk = ChatCompletionChunk(
        id=completion_id,
        created=created_ts,
        model=model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=DeltaMessage(content=content),
                finish_reason=None,
            )
        ],
    )
    yield f"data: {content_chunk.model_dump_json(exclude_none=True)}\n\n"

    final_chunk = ChatCompletionChunk(
        id=completion_id,
        created=created_ts,
        model=model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=DeltaMessage(),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )
    yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
    yield "data: [DONE]\n\n"


def _record_error(
    *,
    ledger,
    request_id: str,
    trace_id: str,
    tier: str,
    model: str,
    cache_status: str,
    routing_score: float,
    routing_reason: str,
    latency_ms: float,
    error_message: str,
    fallback_triggered: bool = False,
    fallback_count: int = 0,
) -> None:
    provider, _ = parse_provider_model(model)
    ledger.record_async(
        LedgerEntry(
            request_id=request_id,
            trace_id=trace_id,
            timestamp=_utc_iso_now(),
            route_tier=tier,
            model_used=model,
            provider=provider,
            cache_status=cache_status,  # type: ignore[arg-type]
            cache_similarity=None,
            routing_score=routing_score,
            routing_reason=routing_reason,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            saved_cost_usd=0.0,
            latency_ms=round(latency_ms, 2),
            fallback_triggered=fallback_triggered,
            fallback_count=fallback_count,
            status="error",
            error_message=error_message[:500],
        )
    )
    record_request_metrics(
        tier=tier,
        model=model,
        cache_status=cache_status,
        status="error",
        latency_seconds=latency_ms / 1000.0,
        cost_usd=0.0,
        saved_cost_usd=0.0,
        prompt_tokens=0,
        completion_tokens=0,
    )
