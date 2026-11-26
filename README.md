# Production AI Gateway

An OpenAI-compatible AI Gateway built with FastAPI, LiteLLM, Redis Stack (RediSearch HNSW vector indexing), local ONNX embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`), distributed circuit breakers, asynchronous SQLite cost accounting, OpenTelemetry + Jaeger tracing, Prometheus metrics, and an interactive Streamlit benchmark dashboard.

---

## Architecture

```mermaid
flowchart LR
    Client["Client App (OpenAI SDK / curl)"] -->|"POST /v1/chat/completions"| API["FastAPI Gateway API"]

    API -->|"1. Classify complexity (<15ms)"| Router["Two-Stage Router (Heuristics + Centroids)"]
    Router -->|"2. Embed once & lookup"| Cache["Redis Stack HNSW Cache (COSINE >= 0.92)"]

    Cache -->|"Cache HIT ($0.00)"| API
    Cache -->|"Cache MISS / BYPASS"| CB["Distributed Circuit Breaker (CLOSED / OPEN / HALF_OPEN)"]

    CB -->|"Healthy Primary"| Tier1["Tier 1 Fast (gpt-4o-mini -> gemini-2.5-flash)"]
    CB -->|"Healthy Primary"| Tier2["Tier 2 Frontier (gpt-4o -> claude-3-5-sonnet)"]
    CB -->|"OPEN / 429 / 5xx / Timeout"| Fallback["Automatic Fallback Chain"]

    API -.->|"Async non-blocking write"| Ledger["SQLite Accounting Ledger (WAL)"]
    API -.->|"OTLP gRPC spans"| Jaeger["Jaeger Tracing"]
    API -.->|"/metrics"| Prom["Prometheus Metrics"]
    Ledger --> Dash["Streamlit Dashboard"]
```

---

## Key Features

- **OpenAI-Compatible API (`POST /v1/chat/completions`):** Supports both non-streaming JSON and SSE streaming (`stream: true`), control headers (`X-Route-Tier`, `X-Bypass-Cache`, `X-Inject-Fault`), and full diagnostic response headers (`X-Gateway-Request-Id`, `X-Gateway-Model-Used`, `X-Gateway-Route-Tier`, `X-Gateway-Cache-Status`, `X-Gateway-Cost-USD`, `X-Gateway-Latency-Ms`, `X-Gateway-Fallback-Triggered`).
- **Two-Stage Intelligent Complexity Routing:** Combines sub-millisecond structural/keyword heuristics with cosine comparison against pre-computed Simple vs. Complex prototype centroids using a single local `BAAI/bge-small-en-v1.5` embedding per request.
- **Redis Stack HNSW Semantic Cache:** Scoped by `system_prompt_hash`, `turn_count`, and `temperature <= 0.2`, with configurable cosine similarity threshold (`0.92`) and TTL (`3600s`).
- **Distributed Circuit Breakers & Automatic Fallbacks:** Redis-backed `CLOSED -> OPEN -> HALF_OPEN` state machine per `(provider, model)` with sliding failure windows, single-probe `SET NX` locking, and immediate short-circuiting to healthy fallback models on `429`, `5xx`, timeouts, and connection errors (while passing `400` client errors straight through without tripping circuits).
- **Zero-Cost Mock & Chaos Mode (`GATEWAY_MOCK_MODE=true`):** Simulates realistic Tier 1 (~180ms) and Tier 2 (~950ms) latencies, token accounting, deterministic responses, and configurable fault injection for testing and benchmarking without paid API keys.
- **Observability & Accounting:** Explicit OpenTelemetry child spans (`gateway.route_classify`, `gateway.cache_lookup`, `gateway.circuit_check`, `gateway.llm_invoke`, `gateway.cache_store`), `structlog` JSON logs correlated with `trace_id`, Prometheus `/metrics`, and non-blocking async SQLite cost/latency ledger persistence.

---

## Quickstart

### 1. Docker Compose (Gateway + Redis Stack + Jaeger + Dashboard)

```bash
cp .env.example .env
make up
```

Services exposed:
- **AI Gateway API:** `http://localhost:8000` (Swagger UI at `/docs`, Prometheus at `/metrics`)
- **Streamlit Dashboard:** `http://localhost:8501`
- **Jaeger Tracing UI:** `http://localhost:16686`
- **Redis Stack:** `localhost:6379`

### 2. Local Development (`uv` + `make`)

```bash
make install
make run        # Starts FastAPI gateway on :8000 (mock mode by default)
make dashboard  # Starts Streamlit dashboard on :8501
```

### 3. Tests, Linting & Benchmark

```bash
make test       # Runs unit + integration pytest suite
make lint       # Runs ruff checks
make benchmark  # Runs 150-prompt Baseline vs Gateway (Normal & Chaos) benchmark
```

---

## Example `curl` Commands

### Auto-Routed Simple Request (Tier 1) + Semantic Cache Hit on Paraphrase

```bash
# 1st call: MISS -> routed to fast tier (gpt-4o-mini)
curl -i -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What does HTTP 429 mean?"}]
  }'

# 2nd call (paraphrased): HIT -> $0.00 cost, <15ms latency
curl -i -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "Explain what the HTTP 429 status code means."}]
  }'
```

### Complex Request with Simulated Primary Outage (Automatic Fallback)

```bash
curl -i -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Bypass-Cache: true" \
  -H "X-Inject-Fault: gpt-4o:rate_limit" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Architect a multi-region distributed rate limiter and analyze CAP theorem trade-offs."}]
  }'
```

### Streaming SSE Request

```bash
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "stream": true,
    "messages": [{"role": "user", "content": "Explain TCP vs UDP briefly."}]
  }'
```

### Admin & Observability Endpoints

```bash
curl http://localhost:8000/health
curl http://localhost:8000/admin/circuits
curl http://localhost:8000/admin/stats
curl -X POST http://localhost:8000/admin/circuits/openai/gpt-4o/reset
curl -X POST http://localhost:8000/admin/cache/flush
```

---

## Benchmark Results (150-Prompt Workload, Mock & Chaos Mode)

Workload: 60 Simple tasks, 45 Complex tasks, and 45 Semantic Paraphrases evaluated via `benchmarks/run_benchmark.py` and `benchmarks/evaluator.py`.

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | Cost / 1k Req | Savings | Cache Hit | Fail % | Fallbacks | Quality (0–100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Direct Frontier)** | 981.3 | 1479.4 | 1479.7 | $0.5082 | 0.0% | 0.0% | 0.0% | 0 | 98.4 |
| **Baseline (Chaos 20%)** | 901.6 | 1120.8 | 1173.9 | $0.3519 | 30.8% | 0.0% | 26.0% | 0 | 97.8 |
| **Gateway (Normal)** | 591.5 | 1269.1 | 1445.2 | $0.2612 | **48.6%** | 28.0% *(93.3% paraphrase recall, 0.0% FP)* | **0.0%** | 0 | **98.4** |
| **Gateway (Chaos 20%)** | 627.9 | 1467.8 | 1663.5 | $0.2791 | **45.1%** | 28.0% | **0.0%** | 29 | **98.4** |
