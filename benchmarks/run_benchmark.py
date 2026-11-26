"""Benchmark runner comparing Baseline (Direct Frontier) vs. Gateway (Normal & Chaos)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.accounting.pricing import compute_cost_usd
from app.config import GatewaySettings
from app.main import create_app
from app.providers.mock_provider import MockProvider
from app.schemas import ChatMessage
from benchmarks.evaluator import evaluate_response

WORKLOAD_PATH = Path(__file__).parent / "workload.jsonl"
RESULTS_PATH = Path(__file__).parent / "results" / "latest_benchmark.json"


def load_workload(path: Path = WORKLOAD_PATH) -> list[dict[str, Any]]:
    """Load the 150-prompt JSONL workload."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def _summarize_mode(
    *,
    mode_name: str,
    records: list[dict[str, Any]],
    baseline_cost_per_1k: float | None = None,
) -> dict[str, Any]:
    latencies = [r["latency_ms"] for r in records]
    costs = [r["cost_usd"] for r in records]
    qualities = [r["quality_score"] for r in records if r["status"] == "success"]
    total = len(records)
    failures = sum(1 for r in records if r["status"] != "success")
    cache_hits = sum(1 for r in records if r["cache_status"] == "HIT")
    fallbacks = sum(1 for r in records if r["fallback_triggered"])
    fast_count = sum(1 for r in records if r["route_tier"] == "fast")
    frontier_count = sum(1 for r in records if r["route_tier"] == "frontier")

    para_records = [r for r in records if r["is_paraphrase"]]
    para_hits = sum(1 for r in para_records if r["cache_status"] == "HIT")

    non_para_records = [r for r in records if not r["is_paraphrase"]]
    non_para_hits = [r for r in non_para_records if r["cache_status"] == "HIT"]
    false_positives = sum(1 for r in non_para_hits if r["quality_score"] < 80.0)

    routed_items = [r for r in records if r["expected_tier"] in ("fast", "frontier")]
    routing_correct = sum(
        1 for r in routed_items if r["route_tier"] == r["expected_tier"]
    )

    total_cost = sum(costs)
    cost_per_1k = (total_cost / total) * 1000.0 if total else 0.0
    savings_pct = 0.0
    if baseline_cost_per_1k and baseline_cost_per_1k > 0:
        savings_pct = ((baseline_cost_per_1k - cost_per_1k) / baseline_cost_per_1k) * 100.0

    return {
        "mode": mode_name,
        "total_requests": total,
        "successful_requests": total - failures,
        "failed_requests": failures,
        "failure_rate_pct": round((failures / total) * 100.0, 2) if total else 0.0,
        "p50_latency_ms": round(_percentile(latencies, 50.0), 2),
        "p95_latency_ms": round(_percentile(latencies, 95.0), 2),
        "p99_latency_ms": round(_percentile(latencies, 99.0), 2),
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_1k_requests_usd": round(cost_per_1k, 4),
        "cost_savings_pct": round(savings_pct, 2),
        "cache_hits": cache_hits,
        "cache_hit_rate_pct": round((cache_hits / total) * 100.0, 2) if total else 0.0,
        "paraphrase_cache_hit_rate_pct": round(
            (para_hits / len(para_records)) * 100.0, 2
        )
        if para_records
        else 0.0,
        "cache_false_positive_rate_pct": round(
            (false_positives / len(non_para_records)) * 100.0, 2
        )
        if non_para_records
        else 0.0,
        "non_paraphrase_cache_hits": len(non_para_hits),
        "fallbacks_triggered": fallbacks,
        "avg_quality_score": round(float(np.mean(qualities)) if qualities else 0.0, 2),
        "routing_accuracy_pct": round(
            (routing_correct / len(routed_items)) * 100.0, 2
        )
        if routed_items
        else 0.0,
        "tier_distribution": {
            "fast": fast_count,
            "frontier": frontier_count,
        },
    }


async def _run_baseline_mode(
    workload: list[dict[str, Any]],
    *,
    chaos_rate: float,
    latency_scale: float,
    concurrency: int,
) -> list[dict[str, Any]]:
    """Direct calls to primary Frontier model (no routing, no semantic cache, no fallback)."""
    provider = MockProvider(chaos_rate=chaos_rate, latency_scale=latency_scale, seed=42)
    sem = asyncio.Semaphore(concurrency)

    async def _one(item: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            t0 = time.perf_counter()
            msgs = [ChatMessage(role="user", content=item["prompt"])]
            try:
                res = await provider.complete(
                    full_model="gpt-4o",
                    messages=msgs,
                    attempt_index=0,
                    inject_fault=None,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                cost_usd = compute_cost_usd("gpt-4o", res.prompt_tokens, res.completion_tokens)
                q_score = evaluate_response(
                    prompt=item["prompt"],
                    response_text=res.content,
                    rubric=item["rubric"],
                )
                return {
                    "id": item["id"],
                    "category": item["category"],
                    "expected_tier": item["expected_tier"],
                    "is_paraphrase": item["is_paraphrase"],
                    "route_tier": "frontier",
                    "model_used": "gpt-4o",
                    "cache_status": "BYPASS",
                    "fallback_triggered": False,
                    "cost_usd": cost_usd,
                    "latency_ms": round(latency_ms, 2),
                    "quality_score": q_score,
                    "status": "success",
                }
            except Exception:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "id": item["id"],
                    "category": item["category"],
                    "expected_tier": item["expected_tier"],
                    "is_paraphrase": item["is_paraphrase"],
                    "route_tier": "frontier",
                    "model_used": "gpt-4o",
                    "cache_status": "BYPASS",
                    "fallback_triggered": False,
                    "cost_usd": 0.0,
                    "latency_ms": round(latency_ms, 2),
                    "quality_score": 0.0,
                    "status": "error",
                }

    return await asyncio.gather(*[_one(it) for it in workload])


async def _run_gateway_mode(
    workload: list[dict[str, Any]],
    *,
    chaos_rate: float,
    latency_scale: float,
    concurrency: int,
    db_path: Path,
) -> list[dict[str, Any]]:
    """Run workload through the full AI Gateway (routing + semantic cache + circuit breakers)."""
    if db_path.exists():
        db_path.unlink()

    settings = GatewaySettings(
        gateway_mock_mode=True,
        gateway_mock_chaos_rate=chaos_rate,
        gateway_mock_latency_scale=latency_scale,
        redis_allow_in_memory_fallback=True,
        redis_url="redis://127.0.0.1:63999/0",
        sqlite_db_path=str(db_path),
        otel_enabled=False,
        circuit_failure_threshold=4,
        circuit_window_seconds=60,
        circuit_cooldown_seconds=30,
        max_retries_per_model=0,
        cache_similarity_threshold=0.92,
    )
    app = create_app(settings)
    sem = asyncio.Semaphore(concurrency)

    originals = [it for it in workload if not it["is_paraphrase"]]
    paraphrases = [it for it in workload if it["is_paraphrase"]]

    async def _send(client: httpx.AsyncClient, item: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            t0 = time.perf_counter()
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": item["prompt"]}],
                    "temperature": 0.0,
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return {
                    "id": item["id"],
                    "category": item["category"],
                    "expected_tier": item["expected_tier"],
                    "is_paraphrase": item["is_paraphrase"],
                    "route_tier": resp.headers.get("X-Gateway-Route-Tier", "unknown"),
                    "model_used": resp.headers.get("X-Gateway-Model-Used", "none"),
                    "cache_status": resp.headers.get("X-Gateway-Cache-Status", "MISS"),
                    "fallback_triggered": resp.headers.get("X-Gateway-Fallback-Triggered") == "true",
                    "cost_usd": 0.0,
                    "latency_ms": round(latency_ms, 2),
                    "quality_score": 0.0,
                    "status": "error",
                }
            body = resp.json()
            content = body["choices"][0]["message"]["content"] or ""
            q_score = evaluate_response(
                prompt=item["prompt"],
                response_text=content,
                rubric=item["rubric"],
            )
            return {
                "id": item["id"],
                "category": item["category"],
                "expected_tier": item["expected_tier"],
                "is_paraphrase": item["is_paraphrase"],
                "route_tier": resp.headers.get("X-Gateway-Route-Tier", "fast"),
                "model_used": resp.headers.get("X-Gateway-Model-Used", "unknown"),
                "cache_status": resp.headers.get("X-Gateway-Cache-Status", "MISS"),
                "fallback_triggered": resp.headers.get("X-Gateway-Fallback-Triggered") == "true",
                "cost_usd": float(resp.headers.get("X-Gateway-Cost-USD", 0.0)),
                "latency_ms": round(latency_ms, 2),
                "quality_score": q_score,
                "status": "success",
            }

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            phase1 = await asyncio.gather(*[_send(client, it) for it in originals])
            phase2 = await asyncio.gather(*[_send(client, it) for it in paraphrases])
            await app.state.ledger.flush()

    by_id = {r["id"]: r for r in [*phase1, *phase2]}
    return [by_id[it["id"]] for it in workload]


async def run_all_benchmarks(
    *,
    latency_scale: float = 1.0,
    concurrency: int = 12,
    chaos_rate: float = 0.20,
    output_path: Path = RESULTS_PATH,
) -> dict[str, Any]:
    """Execute Baseline, Baseline (Chaos), Gateway (Normal), and Gateway (Chaos) modes."""
    workload = load_workload()
    print(f"Loaded {len(workload)} prompts from {WORKLOAD_PATH}")

    print("1/4 Running Baseline (Direct Frontier gpt-4o, 0% chaos)...")
    baseline_records = await _run_baseline_mode(
        workload, chaos_rate=0.0, latency_scale=latency_scale, concurrency=concurrency
    )
    baseline_summary = _summarize_mode(mode_name="Baseline (Direct Frontier)", records=baseline_records)
    base_cost_1k = baseline_summary["cost_per_1k_requests_usd"]

    print(f"2/4 Running Baseline Chaos (Direct Frontier gpt-4o, {int(chaos_rate*100)}% chaos)...")
    baseline_chaos_records = await _run_baseline_mode(
        workload, chaos_rate=chaos_rate, latency_scale=latency_scale, concurrency=concurrency
    )
    baseline_chaos_summary = _summarize_mode(
        mode_name="Baseline (Chaos 20%)",
        records=baseline_chaos_records,
        baseline_cost_per_1k=base_cost_1k,
    )

    print("3/4 Running Gateway (Normal: Routing + Semantic Cache + Fallback)...")
    gw_normal_records = await _run_gateway_mode(
        workload,
        chaos_rate=0.0,
        latency_scale=latency_scale,
        concurrency=concurrency,
        db_path=Path("data/benchmark_normal.db"),
    )
    gw_normal_summary = _summarize_mode(
        mode_name="Gateway (Normal)",
        records=gw_normal_records,
        baseline_cost_per_1k=base_cost_1k,
    )

    print(f"4/4 Running Gateway (Chaos: {int(chaos_rate*100)}% injected primary faults)...")
    gw_chaos_records = await _run_gateway_mode(
        workload,
        chaos_rate=chaos_rate,
        latency_scale=latency_scale,
        concurrency=concurrency,
        db_path=Path("data/benchmark_chaos.db"),
    )
    gw_chaos_summary = _summarize_mode(
        mode_name="Gateway (Chaos 20%)",
        records=gw_chaos_records,
        baseline_cost_per_1k=base_cost_1k,
    )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "workload_size": len(workload),
        "chaos_rate": chaos_rate,
        "latency_scale": latency_scale,
        "summary": {
            "baseline": baseline_summary,
            "baseline_chaos": baseline_chaos_summary,
            "gateway_normal": gw_normal_summary,
            "gateway_chaos": gw_chaos_summary,
        },
        "details": {
            "baseline": baseline_records,
            "baseline_chaos": baseline_chaos_records,
            "gateway_normal": gw_normal_records,
            "gateway_chaos": gw_chaos_records,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report_table(report["summary"])
    print(f"\nSaved full benchmark report to {output_path}")
    return report


def _print_report_table(summary: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 104)
    print(
        f"{'Mode':<28} {'p50(ms)':>8} {'p95(ms)':>8} {'p99(ms)':>8} "
        f"{'$/1k Req':>9} {'Savings':>8} {'CacheHit':>9} {'Fail%':>7} {'Fallbacks':>10} {'Quality':>8}"
    )
    print("-" * 104)
    for key in ("baseline", "baseline_chaos", "gateway_normal", "gateway_chaos"):
        m = summary[key]
        print(
            f"{m['mode']:<28} "
            f"{m['p50_latency_ms']:>8.1f} "
            f"{m['p95_latency_ms']:>8.1f} "
            f"{m['p99_latency_ms']:>8.1f} "
            f"${m['cost_per_1k_requests_usd']:>8.4f} "
            f"{m['cost_savings_pct']:>7.1f}% "
            f"{m['cache_hit_rate_pct']:>8.1f}% "
            f"{m['failure_rate_pct']:>6.1f}% "
            f"{m['fallbacks_triggered']:>10d} "
            f"{m['avg_quality_score']:>8.1f}"
        )
    print("=" * 104)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI Gateway 150-prompt benchmark suite.")
    parser.add_argument("--latency-scale", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--chaos-rate", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    asyncio.run(
        run_all_benchmarks(
            latency_scale=args.latency_scale,
            concurrency=args.concurrency,
            chaos_rate=args.chaos_rate,
            output_path=args.output,
        )
    )


if __name__ == "__main__":
    main()
