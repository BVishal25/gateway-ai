"""Executive Streamlit Dashboard for AI Gateway Benchmarks, Live Routing, and Circuit Controls."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000").rstrip("/")
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "data/gateway_ledger.db")
BENCHMARK_RESULTS_PATH = Path(
    os.getenv("BENCHMARK_RESULTS_PATH", "benchmarks/results/latest_benchmark.json")
)

st.set_page_config(
    page_title="AI Gateway Control & Benchmark Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _api_get(path: str, timeout: float = 3.0) -> tuple[bool, Any]:
    try:
        resp = httpx.get(f"{GATEWAY_URL}{path}", timeout=timeout)
        resp.raise_for_status()
        return True, resp.json()
    except Exception as exc:
        return False, str(exc)


def _api_post(
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[bool, httpx.Response | str]:
    try:
        resp = httpx.post(
            f"{GATEWAY_URL}{path}",
            json=json_body,
            headers=headers or {},
            timeout=timeout,
        )
        return True, resp
    except Exception as exc:
        return False, str(exc)


def _load_sqlite_fallback(limit: int = 200) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    db_file = Path(SQLITE_DB_PATH)
    if not db_file.exists():
        return None, []
    try:
        conn = sqlite3.connect(str(db_file))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM request_ledger ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        entries = [dict(r) for r in rows]
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS successful_requests,
                SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS failed_requests,
                SUM(CASE WHEN cache_status = 'HIT' THEN 1 ELSE 0 END) AS cache_hits,
                SUM(CASE WHEN cache_status = 'MISS' THEN 1 ELSE 0 END) AS cache_misses,
                SUM(CASE WHEN cache_status = 'BYPASS' THEN 1 ELSE 0 END) AS cache_bypasses,
                SUM(CASE WHEN route_tier = 'fast' THEN 1 ELSE 0 END) AS fast_tier_requests,
                SUM(CASE WHEN route_tier = 'frontier' THEN 1 ELSE 0 END) AS frontier_tier_requests,
                SUM(CASE WHEN fallback_triggered = 1 THEN 1 ELSE 0 END) AS fallback_requests,
                COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                COALESCE(SUM(saved_cost_usd), 0.0) AS total_saved_cost_usd,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
            FROM request_ledger
            """
        ).fetchone()
        conn.close()
        if not agg or agg["total_requests"] == 0:
            return None, []
        eligible = (agg["cache_hits"] or 0) + (agg["cache_misses"] or 0)
        stats = dict(agg)
        stats["cache_hit_rate"] = (agg["cache_hits"] / eligible) if eligible > 0 else 0.0
        latencies = sorted(float(e["latency_ms"]) for e in entries)
        p95_idx = int(0.95 * (len(latencies) - 1)) if latencies else 0
        stats["p95_latency_ms"] = latencies[p95_idx] if latencies else 0.0
        return stats, entries
    except Exception:
        return None, []


def _render_sidebar() -> None:
    st.sidebar.title("AI Gateway Control")
    st.sidebar.caption(f"Gateway URL: `{GATEWAY_URL}`")
    ok, health = _api_get("/health")
    if ok:
        st.sidebar.success(
            f"Gateway Online ({'Mock Mode' if health.get('mock_mode') else 'Live LiteLLM'})"
        )
        st.sidebar.metric("Redis Backend", str(health.get("redis_backend", "unknown")).upper())
        st.sidebar.metric("Active Chaos Rate", f"{float(health.get('chaos_rate', 0.0))*100:.0f}%")
    else:
        st.sidebar.warning("Gateway API offline — showing local benchmark & SQLite data.")

    if st.sidebar.button("Refresh Dashboard", width="stretch"):
        st.rerun()


def _render_benchmark_tab() -> None:
    st.subheader("150-Prompt Production Benchmark Proof")
    if not BENCHMARK_RESULTS_PATH.exists():
        st.info(
            f"No benchmark report found at `{BENCHMARK_RESULTS_PATH}`. "
            "Run `make benchmark` to generate `latest_benchmark.json`."
        )
        return

    report = json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
    summary = report["summary"]
    base = summary["baseline"]
    base_chaos = summary.get("baseline_chaos", base)
    gw_norm = summary["gateway_normal"]
    gw_chaos = summary["gateway_chaos"]

    st.caption(
        f"Workload: **{report['workload_size']} prompts** (60 simple, 45 complex, 45 semantic paraphrases) | "
        f"Chaos rate: **{int(report.get('chaos_rate', 0.2)*100)}%** | Generated: `{report['generated_at']}`"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    p95_reduction = (
        ((base["p95_latency_ms"] - gw_norm["p95_latency_ms"]) / base["p95_latency_ms"]) * 100.0
        if base["p95_latency_ms"] > 0
        else 0.0
    )
    c1.metric(
        "p95 Latency (Gateway)",
        f"{gw_norm['p95_latency_ms']:.0f} ms",
        delta=f"-{p95_reduction:.1f}% vs Baseline ({base['p95_latency_ms']:.0f} ms)",
    )
    c2.metric(
        "Cost / 1k Requests",
        f"${gw_norm['cost_per_1k_requests_usd']:.4f}",
        delta=f"-{gw_norm['cost_savings_pct']:.1f}% vs ${base['cost_per_1k_requests_usd']:.4f}",
    )
    c3.metric(
        "Semantic Cache Hit Rate",
        f"{gw_norm['cache_hit_rate_pct']:.1f}%",
        delta=f"Paraphrase Recall: {gw_norm['paraphrase_cache_hit_rate_pct']:.1f}% | FP: {gw_norm['cache_false_positive_rate_pct']:.1f}%",
    )
    c4.metric(
        "Failure Rate Under 20% Chaos",
        f"{gw_chaos['failure_rate_pct']:.1f}%",
        delta=f"Baseline Chaos: {base_chaos['failure_rate_pct']:.1f}% | Fallbacks: {gw_chaos['fallbacks_triggered']}",
        delta_color="inverse" if gw_chaos["failure_rate_pct"] > 0 else "normal",
    )
    c5.metric(
        "Quality Score (0–100)",
        f"{gw_norm['avg_quality_score']:.1f}",
        delta=f"Chaos: {gw_chaos['avg_quality_score']:.1f} | Baseline: {base['avg_quality_score']:.1f}",
    )

    col_left, col_right = st.columns(2)
    with col_left:
        lat_rows = []
        for mode_obj in (base, gw_norm, gw_chaos):
            for pct_label, field in (
                ("p50", "p50_latency_ms"),
                ("p95", "p95_latency_ms"),
                ("p99", "p99_latency_ms"),
            ):
                lat_rows.append(
                    {
                        "Mode": mode_obj["mode"],
                        "Percentile": pct_label,
                        "Latency (ms)": mode_obj[field],
                    }
                )
        fig_lat = px.bar(
            pd.DataFrame(lat_rows),
            x="Percentile",
            y="Latency (ms)",
            color="Mode",
            barmode="group",
            title="Tail Latency Comparison (p50 / p95 / p99)",
        )
        st.plotly_chart(fig_lat, width="stretch")

    with col_right:
        cost_df = pd.DataFrame(
            [
                {
                    "Mode": m["mode"],
                    "Cost per 1k Requests ($)": m["cost_per_1k_requests_usd"],
                    "Quality Score": m["avg_quality_score"],
                }
                for m in (base, gw_norm, gw_chaos)
            ]
        )
        fig_cost = px.bar(
            cost_df,
            x="Mode",
            y="Cost per 1k Requests ($)",
            color="Mode",
            text_auto=".4f",
            title="Cost per 1,000 Requests (USD)",
        )
        st.plotly_chart(fig_cost, width="stretch")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        resilience_df = pd.DataFrame(
            [
                {
                    "Mode": m["mode"],
                    "Failure Rate (%)": m["failure_rate_pct"],
                    "Fallbacks Triggered": m["fallbacks_triggered"],
                }
                for m in (base, base_chaos, gw_norm, gw_chaos)
            ]
        )
        fig_fail = px.bar(
            resilience_df,
            x="Mode",
            y="Failure Rate (%)",
            color="Mode",
            text_auto=".1f",
            title="Failure Rate Under 20% Upstream Fault Injection",
        )
        st.plotly_chart(fig_fail, width="stretch")

    with col_c2:
        quality_df = pd.DataFrame(
            [
                {
                    "Mode": m["mode"],
                    "Output Quality (0-100)": m["avg_quality_score"],
                    "Routing Accuracy (%)": m["routing_accuracy_pct"],
                }
                for m in (base, base_chaos, gw_norm, gw_chaos)
            ]
        )
        fig_qual = go.Figure(
            data=[
                go.Bar(
                    name="Quality Score (0-100)",
                    x=quality_df["Mode"],
                    y=quality_df["Output Quality (0-100)"],
                ),
                go.Bar(
                    name="Routing Accuracy (%)",
                    x=quality_df["Mode"],
                    y=quality_df["Routing Accuracy (%)"],
                ),
            ]
        )
        fig_qual.update_layout(
            barmode="group",
            title="Output Quality & Intelligent Routing Accuracy",
            yaxis_range=[0, 108],
        )
        st.plotly_chart(fig_qual, width="stretch")

    st.markdown("### Detailed Summary Table")
    summary_table = pd.DataFrame(
        [
            {
                "Mode": m["mode"],
                "p50 (ms)": m["p50_latency_ms"],
                "p95 (ms)": m["p95_latency_ms"],
                "p99 (ms)": m["p99_latency_ms"],
                "$/1k Req": m["cost_per_1k_requests_usd"],
                "Savings %": m["cost_savings_pct"],
                "Cache Hit %": m["cache_hit_rate_pct"],
                "False Positive %": m["cache_false_positive_rate_pct"],
                "Failure %": m["failure_rate_pct"],
                "Fallbacks": m["fallbacks_triggered"],
                "Quality (0-100)": m["avg_quality_score"],
            }
            for m in (base, base_chaos, gw_norm, gw_chaos)
        ]
    )
    st.dataframe(summary_table, width="stretch", hide_index=True)


def _render_live_traffic_tab() -> None:
    st.subheader("Live Traffic, Routing Distribution & Cost Ledger")
    ok_stats, stats = _api_get("/admin/stats")
    ok_ledger, entries = _api_get("/admin/ledger?limit=200")

    if not ok_stats or not ok_ledger:
        st.info("Live API unavailable; reading directly from SQLite ledger if present.")
        stats, entries = _load_sqlite_fallback(limit=200)
        if not stats:
            st.warning("No ledger entries recorded yet. Send traffic or run `make benchmark`.")
            return

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Requests", f"{stats['total_requests']}")
    k2.metric("Cache Hit Rate", f"{stats['cache_hit_rate']*100:.1f}%", delta=f"{stats['cache_hits']} hits")
    k3.metric("Cumulative Spend", f"${stats['total_cost_usd']:.6f}")
    k4.metric("Cumulative Cost Saved", f"${stats['total_saved_cost_usd']:.6f}")
    k5.metric("p95 Latency", f"{stats['p95_latency_ms']:.1f} ms", delta=f"avg {stats['avg_latency_ms']:.1f} ms")

    if not entries:
        st.info("No request rows recorded yet.")
        return

    df = pd.DataFrame(entries)
    col1, col2 = st.columns(2)
    with col1:
        def _outcome_bucket(row: pd.Series) -> str:
            if row["cache_status"] == "HIT":
                return "Semantic Cache HIT"
            return f"Tier: {row['route_tier']}"

        df["Outcome"] = df.apply(_outcome_bucket, axis=1)
        fig_pie = px.pie(
            df,
            names="Outcome",
            title="Traffic Split: Fast Tier vs. Frontier Tier vs. Cache Hit",
            hole=0.45,
        )
        st.plotly_chart(fig_pie, width="stretch")

    with col2:
        model_counts = df.groupby("model_used", as_index=False).size().rename(columns={"size": "Requests"})
        fig_models = px.bar(
            model_counts,
            x="model_used",
            y="Requests",
            color="model_used",
            title="Requests Handled per Model",
        )
        st.plotly_chart(fig_models, width="stretch")

    st.markdown("### Recent Request Traces & Accounting Ledger")
    display_cols = [
        "request_id",
        "trace_id",
        "route_tier",
        "model_used",
        "cache_status",
        "routing_score",
        "prompt_tokens",
        "completion_tokens",
        "cost_usd",
        "saved_cost_usd",
        "latency_ms",
        "fallback_triggered",
        "status",
    ]
    present_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(df[present_cols].head(50), width="stretch", hide_index=True)


def _render_circuits_tab() -> None:
    st.subheader("Distributed Circuit Breakers & Chaos Controls")

    ok_cb, cb_data = _api_get("/admin/circuits")
    ok_chaos, chaos_data = _api_get("/admin/chaos")

    if not ok_cb:
        st.warning(
            f"Cannot reach live Gateway API at `{GATEWAY_URL}`. Start it with `make run` or `make up`."
        )
        return

    ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
    with ctrl1:
        current_rate = float(chaos_data.get("chaos_rate", 0.0)) if ok_chaos else 0.0
        new_rate = st.slider(
            "Mock Mode Chaos Failure Rate (%)",
            min_value=0,
            max_value=50,
            value=int(round(current_rate * 100)),
            step=5,
        )
        if st.button("Apply Chaos Rate"):
            ok, resp = _api_post("/admin/chaos", json_body={"chaos_rate": new_rate / 100.0})
            if ok and isinstance(resp, httpx.Response) and resp.status_code == 200:
                st.success(f"Chaos rate updated to {new_rate}%")
                st.rerun()
            else:
                st.error(f"Failed to update chaos rate: {resp}")

    with ctrl2:
        st.write("")
        st.write("")
        if st.button("Reset All Circuits", width="stretch"):
            _api_post("/admin/circuits/reset")
            st.rerun()

    with ctrl3:
        st.write("")
        st.write("")
        if st.button("Flush Semantic Cache", width="stretch"):
            ok, resp = _api_post("/admin/cache/flush")
            if ok and isinstance(resp, httpx.Response) and resp.status_code == 200:
                st.success(f"Flushed {resp.json().get('flushed_entries', 0)} cached entries")

    circuits = cb_data.get("circuits", [])
    st.markdown("### Live Provider / Model Circuit States")
    for c in circuits:
        col_a, col_b, col_c, col_d, col_e = st.columns([2.2, 1.2, 1.5, 1.1, 1.1])
        state_str = c["state"]
        badge = "🟢 CLOSED" if state_str == "CLOSED" else ("🟡 HALF_OPEN" if state_str == "HALF_OPEN" else "🔴 OPEN")
        col_a.markdown(f"**{c['full_model']}** (`{c['provider']}`)")
        col_b.markdown(badge)
        col_c.caption(
            f"Failures: {c['failure_count']}/{c['failure_threshold']} | Cooldown: {c['cooldown_remaining_seconds']}s"
        )
        if col_d.button("Simulate Outage", key=f"trip_{c['full_model']}"):
            _api_post(f"/admin/circuits/{c['provider']}/{c['model']}/trip")
            st.rerun()
        if col_e.button("Reset", key=f"reset_{c['full_model']}"):
            _api_post(f"/admin/circuits/{c['provider']}/{c['model']}/reset")
            st.rerun()

    st.divider()
    st.markdown("### Send Live Test Request & Inspect Gateway Headers")
    with st.form("test_request_form"):
        prompt = st.text_area(
            "Prompt",
            value="Debug why a SQL LEFT JOIN with a WHERE filter on the right table drops unmatched rows.",
            height=90,
        )
        f1, f2, f3 = st.columns(3)
        route_tier = f1.selectbox("X-Route-Tier", ["auto", "fast", "frontier"])
        bypass_cache = f2.selectbox("X-Bypass-Cache", ["false", "true"])
        inject_fault = f3.selectbox(
            "X-Inject-Fault (Mock Mode)",
            ["none", "rate_limit", "timeout", "server_error", "bad_request"],
        )
        submitted = st.form_submit_button("Send Test Request")

    if submitted:
        req_headers = {
            "X-Route-Tier": route_tier,
            "X-Bypass-Cache": bypass_cache,
        }
        if inject_fault != "none":
            req_headers["X-Inject-Fault"] = inject_fault

        ok, resp = _api_post(
            "/v1/chat/completions",
            headers=req_headers,
            json_body={
                "model": "auto",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            },
        )
        if ok and isinstance(resp, httpx.Response):
            gw_headers = {
                k: v for k, v in resp.headers.items() if k.lower().startswith("x-gateway-")
            }
            st.write(f"**HTTP Status:** `{resp.status_code}`")
            st.json(gw_headers)
            try:
                body = resp.json()
                if resp.status_code == 200:
                    st.markdown("**Assistant Output:**")
                    st.write(body["choices"][0]["message"]["content"])
                else:
                    st.error(body)
            except Exception:
                st.text(resp.text)
        else:
            st.error(f"Request error: {resp}")


def main() -> None:
    st.title("⚡ Production AI Gateway Dashboard")
    _render_sidebar()

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Benchmark Proof",
            "🚦 Live Traffic & Routing",
            "🛡️ Circuit Breakers & Chaos Controls",
        ]
    )
    with tab1:
        _render_benchmark_tab()
    with tab2:
        _render_live_traffic_tab()
    with tab3:
        _render_circuits_tab()


if __name__ == "__main__":
    main()
