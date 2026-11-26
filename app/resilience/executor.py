"""Resilient LLM execution engine orchestrating timeouts, retries, circuit breakers, and fallbacks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

import litellm
import structlog

from app.accounting.pricing import count_messages_tokens, count_tokens
from app.config import GatewaySettings
from app.providers.mock_provider import MockProvider
from app.resilience.circuit_breaker import (
    CircuitBreakerManager,
    is_circuit_tripping_error,
)
from app.schemas import ChatCompletionRequest, ChatMessage
from app.telemetry.metrics import record_fallback

logger = structlog.get_logger(__name__)


class AllProvidersFailedError(Exception):
    """Raised when every model in the fallback chain is open or failed."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or []


@dataclass
class ExecutionResult:
    """Result of a non-streaming resilient LLM execution."""

    content: str
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    fallback_triggered: bool
    fallback_count: int


@dataclass
class StreamSession:
    """Initialized streaming session ready to yield chunks after fallback resolution."""

    model_used: str
    fallback_triggered: bool
    fallback_count: int
    prompt_tokens: int
    chunks: AsyncIterator[str]


class ResilientExecutor:
    """Executes LLM requests across a tier's model chain with circuit breaking and fallbacks."""

    def __init__(
        self,
        *,
        settings: GatewaySettings,
        circuit_breaker: CircuitBreakerManager,
        mock_provider: MockProvider,
    ) -> None:
        self.settings = settings
        self.circuit_breaker = circuit_breaker
        self.mock_provider = mock_provider

    async def execute(
        self,
        *,
        request: ChatCompletionRequest,
        tier: str,
        model_chain: Sequence[str],
        inject_fault: str | None = None,
    ) -> ExecutionResult:
        """Execute a non-streaming completion across the model fallback chain."""
        errors: list[str] = []
        fallback_count = 0
        previous_model: str | None = None

        for attempt_idx, full_model in enumerate(model_chain):
            allowed, is_probe = await self.circuit_breaker.allow_request(full_model)
            if not allowed:
                msg = f"{full_model}: circuit OPEN (short-circuited)"
                errors.append(msg)
                logger.info("circuit_short_circuit", model=full_model, tier=tier)
                if previous_model is not None:
                    record_fallback(tier, previous_model, full_model)
                previous_model = full_model
                fallback_count += 1
                continue

            if attempt_idx > 0 and previous_model is not None:
                record_fallback(tier, previous_model, full_model)

            retries = 0 if is_probe else self.settings.max_retries_per_model
            for try_num in range(retries + 1):
                try:
                    result = await asyncio.wait_for(
                        self._invoke_single(
                            request=request,
                            full_model=full_model,
                            attempt_index=attempt_idx,
                            inject_fault=inject_fault,
                        ),
                        timeout=self.settings.request_timeout_seconds,
                    )
                    await self.circuit_breaker.record_success(full_model)
                    return ExecutionResult(
                        content=result["content"],
                        model_used=full_model,
                        prompt_tokens=result["prompt_tokens"],
                        completion_tokens=result["completion_tokens"],
                        fallback_triggered=attempt_idx > 0 or fallback_count > 0,
                        fallback_count=fallback_count,
                    )
                except Exception as exc:
                    if not is_circuit_tripping_error(exc):
                        # Client 4xx error — do not trip circuit and do not fall back
                        raise
                    await self.circuit_breaker.record_failure(full_model, exc)
                    errors.append(f"{full_model} (try {try_num + 1}): {exc}")
                    logger.warning(
                        "provider_attempt_failed",
                        model=full_model,
                        tier=tier,
                        try_num=try_num + 1,
                        error=str(exc),
                    )
                    # If probe failed or retries exhausted, break to next model
                    if is_probe:
                        break

            previous_model = full_model
            fallback_count += 1

        raise AllProvidersFailedError(
            f"All models exhausted for tier '{tier}'",
            errors=errors,
        )

    async def start_stream(
        self,
        *,
        request: ChatCompletionRequest,
        tier: str,
        model_chain: Sequence[str],
        inject_fault: str | None = None,
    ) -> StreamSession:
        """Open a streaming session on the first healthy model, resolving fallbacks before streaming starts."""
        errors: list[str] = []
        fallback_count = 0
        previous_model: str | None = None

        for attempt_idx, full_model in enumerate(model_chain):
            allowed, _is_probe = await self.circuit_breaker.allow_request(full_model)
            if not allowed:
                errors.append(f"{full_model}: circuit OPEN")
                if previous_model is not None:
                    record_fallback(tier, previous_model, full_model)
                previous_model = full_model
                fallback_count += 1
                continue

            if attempt_idx > 0 and previous_model is not None:
                record_fallback(tier, previous_model, full_model)

            try:
                raw_iter = await asyncio.wait_for(
                    self._open_stream(
                        request=request,
                        full_model=full_model,
                        attempt_index=attempt_idx,
                        inject_fault=inject_fault,
                    ),
                    timeout=self.settings.request_timeout_seconds,
                )
                # Pull the first chunk eagerly so connection/429/500 errors trigger fallback before headers flush.
                first_chunk: str | None = None
                try:
                    first_chunk = await asyncio.wait_for(
                        anext(raw_iter),
                        timeout=self.settings.request_timeout_seconds,
                    )
                except StopAsyncIteration:
                    first_chunk = ""

                async def _wrapped_stream(
                    _first: str | None = first_chunk,
                    _iter: AsyncIterator[str] = raw_iter,
                    _model: str = full_model,
                ) -> AsyncIterator[str]:
                    try:
                        if _first:
                            yield _first
                        async for item in _iter:
                            if item:
                                yield item
                        await self.circuit_breaker.record_success(_model)
                    except Exception as stream_exc:
                        await self.circuit_breaker.record_failure(_model, stream_exc)
                        raise

                prompt_tokens = count_messages_tokens(request.messages, full_model)
                return StreamSession(
                    model_used=full_model,
                    fallback_triggered=attempt_idx > 0 or fallback_count > 0,
                    fallback_count=fallback_count,
                    prompt_tokens=prompt_tokens,
                    chunks=_wrapped_stream(),
                )
            except Exception as exc:
                if not is_circuit_tripping_error(exc):
                    raise
                await self.circuit_breaker.record_failure(full_model, exc)
                errors.append(f"{full_model}: {exc}")
                logger.warning(
                    "provider_stream_start_failed",
                    model=full_model,
                    tier=tier,
                    error=str(exc),
                )
                previous_model = full_model
                fallback_count += 1

        raise AllProvidersFailedError(
            f"All streaming models exhausted for tier '{tier}'",
            errors=errors,
        )

    async def _invoke_single(
        self,
        *,
        request: ChatCompletionRequest,
        full_model: str,
        attempt_index: int,
        inject_fault: str | None,
    ) -> dict[str, Any]:
        if self.settings.gateway_mock_mode:
            mock_res = await self.mock_provider.complete(
                full_model=full_model,
                messages=request.messages,
                attempt_index=attempt_index,
                inject_fault=inject_fault,
            )
            return {
                "content": mock_res.content,
                "prompt_tokens": mock_res.prompt_tokens,
                "completion_tokens": mock_res.completion_tokens,
            }

        kwargs: dict[str, Any] = {
            "model": full_model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "timeout": self.settings.request_timeout_seconds,
            "num_retries": 0,
        }
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.tools is not None:
            kwargs["tools"] = request.tools
        if request.tool_choice is not None:
            kwargs["tool_choice"] = request.tool_choice
        if request.response_format is not None:
            kwargs["response_format"] = request.response_format
        if request.stop is not None:
            kwargs["stop"] = request.stop

        resp = await litellm.acompletion(**kwargs)
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        if prompt_tokens == 0:
            prompt_tokens = count_messages_tokens(request.messages, full_model)
        if completion_tokens == 0:
            completion_tokens = count_tokens(content, full_model)
        return {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    async def _open_stream(
        self,
        *,
        request: ChatCompletionRequest,
        full_model: str,
        attempt_index: int,
        inject_fault: str | None,
    ) -> AsyncIterator[str]:
        if self.settings.gateway_mock_mode:
            return self.mock_provider.stream(
                full_model=full_model,
                messages=request.messages,
                attempt_index=attempt_index,
                inject_fault=inject_fault,
            )

        kwargs: dict[str, Any] = {
            "model": full_model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": True,
            "timeout": self.settings.request_timeout_seconds,
            "num_retries": 0,
        }
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens

        resp_stream = await litellm.acompletion(**kwargs)

        async def _litellm_chunk_iter() -> AsyncIterator[str]:
            async for chunk in resp_stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None) if delta else None
                if text:
                    yield text

        return _litellm_chunk_iter()


def messages_to_text_preview(messages: Sequence[ChatMessage]) -> str:
    """Return a concise preview for logging."""
    if not messages:
        return ""
    last = messages[-1].content
    return str(last)[:100]
