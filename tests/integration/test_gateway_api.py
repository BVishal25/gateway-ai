"""End-to-end integration tests for the AI Gateway FastAPI application."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import GatewaySettings
from app.main import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_ledger.db"
    settings = GatewaySettings(
        gateway_mock_mode=True,
        gateway_mock_latency_scale=0.01,
        redis_allow_in_memory_fallback=True,
        redis_url="redis://127.0.0.1:63999/0",  # Force deterministic in-memory fallback in unit/CI env
        sqlite_db_path=str(db_file),
        otel_enabled=False,
        circuit_failure_threshold=2,
        circuit_cooldown_seconds=30,
        max_retries_per_model=0,
        cache_similarity_threshold=0.90,
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        yield tc


def test_health_and_diagnostic_headers(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["mock_mode"] is True

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "temperature": 0.0,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "Paris."
    assert data["usage"]["total_tokens"] > 0

    expected_headers = [
        "X-Gateway-Request-Id",
        "X-Gateway-Model-Used",
        "X-Gateway-Route-Tier",
        "X-Gateway-Cache-Status",
        "X-Gateway-Cost-USD",
        "X-Gateway-Latency-Ms",
        "X-Gateway-Fallback-Triggered",
    ]
    for h in expected_headers:
        assert h in resp.headers
    assert resp.headers["X-Gateway-Route-Tier"] == "fast"
    assert resp.headers["X-Gateway-Model-Used"] == "gpt-4o-mini"
    assert resp.headers["X-Gateway-Cache-Status"] == "MISS"
    assert resp.headers["X-Gateway-Fallback-Triggered"] == "false"


def test_semantic_cache_hit_on_paraphrase_and_bypass(client: TestClient) -> None:
    # Prime cache
    r1 = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "What does HTTP 429 status code mean?"}],
            "temperature": 0.1,
        },
    )
    assert r1.status_code == 200
    assert r1.headers["X-Gateway-Cache-Status"] == "MISS"

    # Paraphrase hits cache
    r2 = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Explain the meaning of HTTP status code 429."}],
            "temperature": 0.1,
        },
    )
    assert r2.status_code == 200
    assert r2.headers["X-Gateway-Cache-Status"] == "HIT"
    assert float(r2.headers["X-Gateway-Cost-USD"]) == 0.0
    assert "429" in r2.json()["choices"][0]["message"]["content"]

    # Bypass header skips cache
    r3 = client.post(
        "/v1/chat/completions",
        headers={"X-Bypass-Cache": "true"},
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "What does HTTP 429 status code mean?"}],
            "temperature": 0.1,
        },
    )
    assert r3.status_code == 200
    assert r3.headers["X-Gateway-Cache-Status"] == "BYPASS"

    # High temperature skips cache
    r4 = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "What does HTTP 429 status code mean?"}],
            "temperature": 0.9,
        },
    )
    assert r4.status_code == 200
    assert r4.headers["X-Gateway-Cache-Status"] == "BYPASS"

    stats = client.get("/admin/stats").json()
    assert stats["cache_hits"] == 1
    assert stats["total_saved_cost_usd"] > 0.0


def test_fallback_and_circuit_breaker_tripping(client: TestClient) -> None:
    # Complex prompt targets frontier tier (gpt-4o -> anthropic/claude-3-5-sonnet-20241022)
    payload = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": "Architect a distributed cache with sharding and explain CAP theorem trade-offs.",
            }
        ],
        "temperature": 0.0,
    }

    # Inject rate_limit on gpt-4o twice (threshold=2) -> falls back to claude-3-5-sonnet and trips gpt-4o circuit
    for _ in range(2):
        res = client.post(
            "/v1/chat/completions",
            headers={"X-Bypass-Cache": "true", "X-Inject-Fault": "gpt-4o:rate_limit"},
            json=payload,
        )
        assert res.status_code == 200
        assert res.headers["X-Gateway-Fallback-Triggered"] == "true"
        assert res.headers["X-Gateway-Model-Used"] == "anthropic/claude-3-5-sonnet-20241022"

    circuits = client.get("/admin/circuits").json()["circuits"]
    gpt4o_cb = next(c for c in circuits if c["full_model"] == "gpt-4o")
    assert gpt4o_cb["state"] == "OPEN"

    # Subsequent request WITHOUT fault injection still routes directly to fallback because circuit is OPEN
    res_open = client.post(
        "/v1/chat/completions",
        headers={"X-Bypass-Cache": "true"},
        json=payload,
    )
    assert res_open.status_code == 200
    assert res_open.headers["X-Gateway-Fallback-Triggered"] == "true"
    assert res_open.headers["X-Gateway-Model-Used"] == "anthropic/claude-3-5-sonnet-20241022"

    # Manual reset restores CLOSED
    reset_resp = client.post("/admin/circuits/openai/gpt-4o/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["circuit"]["state"] == "CLOSED"

    res_recovered = client.post(
        "/v1/chat/completions",
        headers={"X-Bypass-Cache": "true"},
        json=payload,
    )
    assert res_recovered.status_code == 200
    assert res_recovered.headers["X-Gateway-Model-Used"] == "gpt-4o"
    assert res_recovered.headers["X-Gateway-Fallback-Triggered"] == "false"


def test_bad_request_does_not_trip_circuit(client: TestClient) -> None:
    for _ in range(3):
        resp = client.post(
            "/v1/chat/completions",
            headers={"X-Bypass-Cache": "true", "X-Inject-Fault": "bad_request"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
            },
        )
        assert resp.status_code == 400

    circuits = client.get("/admin/circuits").json()["circuits"]
    mini_cb = next(c for c in circuits if c["full_model"] == "gpt-4o-mini")
    assert mini_cb["state"] == "CLOSED"
    assert mini_cb["failure_count"] == 0


def test_streaming_sse_miss_fallback_and_cache_hit(client: TestClient) -> None:
    # Streaming MISS with timeout fault on primary -> falls back cleanly before headers flush
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"X-Inject-Fault": "gpt-4o-mini:timeout"},
        json={
            "model": "auto",
            "stream": True,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Explain TCP vs UDP briefly."}],
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert stream_resp.headers["X-Gateway-Fallback-Triggered"] == "true"
        assert stream_resp.headers["X-Gateway-Model-Used"] == "gemini/gemini-2.5-flash"
        assert stream_resp.headers["X-Gateway-Cache-Status"] == "MISS"

        lines = [line for line in stream_resp.iter_lines() if line]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert "TCP" in text
        assert chunks[-1]["usage"]["completion_tokens"] > 0

    # Streaming cache HIT on same prompt
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "auto",
            "stream": True,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Explain TCP vs UDP briefly."}],
        },
    ) as hit_stream:
        assert hit_stream.status_code == 200
        assert hit_stream.headers["X-Gateway-Cache-Status"] == "HIT"
        hit_lines = [line for line in hit_stream.iter_lines() if line]
        assert hit_lines[-1] == "data: [DONE]"

    # Metrics & cache flush
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "gateway_requests_total" in metrics.text

    flush_resp = client.post("/admin/cache/flush")
    assert flush_resp.status_code == 200
    assert flush_resp.json()["flushed_entries"] >= 1
