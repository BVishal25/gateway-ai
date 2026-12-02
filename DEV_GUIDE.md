# Production AI Gateway — Developer Architecture & Code Guide

This guide explains the core engineering concepts behind this project, maps the directory structure, and traces how every module connects at startup and during each request.

---

## 1. Core Concepts Behind This Gateway

An **AI Gateway** sits between client applications (using standard OpenAI SDKs or HTTP calls) and upstream LLM providers (OpenAI, Anthropic, Gemini, Ollama). Instead of calling expensive frontier models directly for every prompt, the gateway adds five production capabilities:

1. **OpenAI-Compatible Facade (`POST /v1/chat/completions`)**
   - Clients send standard OpenAI chat completion payloads (`model`, `messages`, `temperature`, `stream`, `tools`, etc.) and receive standard JSON responses or Server-Sent Events (`text/event-stream`).
   - Gateway behavior can be inspected via `X-Gateway-*` response headers and steered per-request via `X-Route-Tier`, `X-Bypass-Cache`, and `X-Inject-Fault`.

2. **Two-Stage Intelligent Complexity Routing (Cost & Latency Optimization)**
   - Not every prompt needs a frontier model (`gpt-4o`). Simple tasks (sentiment classification, JSON formatting, short Q&A) perform just as well on a fast/cheap Tier 1 model (`gpt-4o-mini`) at ~16x lower token cost and ~5x lower latency.
   - **Stage 1 (Heuristics):** Sub-millisecond scoring over token count, code syntax regexes, tool definitions, JSON schema requirements, multi-turn depth, and simple/complex keywords.
   - **Stage 2 (Semantic Prototype Centroids):** Computes cosine similarity of the prompt against pre-computed "Simple" and "Complex" prototype centroids using a local ONNX embedding model (`BAAI/bge-small-en-v1.5`), producing a weighted complexity score (`0.62 * heuristic + 0.38 * semantic`).
   - **Single-Embed Optimization:** The prompt vector computed during routing is passed forward to the semantic cache so each request is embedded **at most once**.

3. **Vector Semantic Caching (RediSearch HNSW)**
   - Exact-match caches miss paraphrased queries (e.g., *"What does HTTP 429 mean?"* vs. *"Explain what the HTTP 429 status code means."*).
   - The gateway stores 384-dimensional L2-normalized `float32` embeddings in **Redis Stack** using an **HNSW** (Hierarchical Navigable Small World) vector index with **COSINE** distance.
   - **Safety & Isolation:** Cache lookups are filtered by `system_prompt_hash` and `turn_count`, and caching is skipped when `temperature > 0.2`, when `tools` / `tool_choice` are used, or when `X-Bypass-Cache: true` is sent.
   - **Graceful Degradation:** If Redis is unreachable and `REDIS_ALLOW_IN_MEMORY_FALLBACK=true`, the cache seamlessly falls back to an in-process dictionary with exact cosine scan and TTL eviction.

4. **Distributed Circuit Breakers & Resilient Fallbacks**
   - LLM providers experience transient outages (`429` rate limits, `5xx`, timeouts). Repeatedly calling a failing primary wastes latency and money.
   - Each `(provider, model)` pair has a **3-state circuit breaker** (`CLOSED` → `OPEN` → `HALF_OPEN`) backed by Redis hashes, sliding-window sorted sets (`ZSET`), and single-probe distributed locks (`SET ... NX`).
   - **Error Classification:** Transient provider errors (`429`, `5xx`, timeouts, network errors) trip the circuit and trigger automatic fallback down the tier's `model_chain`. Client mistakes (`400`, `401`, `403`, `404`, `422`) pass straight back to the caller without tripping circuits or falling back.
   - **Eager Streaming Validation:** For `stream: true`, the executor pulls the **first chunk** before returning HTTP `200` headers so upstream `429`/`5xx` failures still fall back cleanly to the next healthy model.

5. **Non-Blocking Cost Accounting, Telemetry & Chaos Benchmarking**
   - **Accounting Ledger (`SQLite` in WAL mode):** An `asyncio.Queue` decouples request completion from disk I/O so database writes never add tail latency.
   - **Observability:** OpenTelemetry spans wrap each pipeline stage (`gateway.route_classify`, `gateway.cache_lookup`, `gateway.circuit_check`, `gateway.llm_invoke`, `gateway.cache_store`), `structlog` injects `trace_id` / `span_id` into JSON logs, and `/metrics` exposes Prometheus counters/histograms/gauges.
   - **Mock & Chaos Mode (`GATEWAY_MOCK_MODE=true`):** Simulates Tier 1 (~180ms) and Tier 2 (~950ms) latencies, deterministic rubric-accurate answers, and configurable fault injection (`chaos_rate` or `X-Inject-Fault`) with zero external API keys.

---

## 2. Project Structure

```text
project-ai-gateway/
├── app/
│   ├── __init__.py                  # Package version (__version__ = "0.1.0")
│   ├── main.py                      # FastAPI factory, lifespan wiring, middleware, routers
│   ├── config.py                    # Pydantic GatewaySettings (.env) & parse_provider_model()
│   ├── schemas.py                   # OpenAI request/response/chunk + Admin/Ledger Pydantic models
│   ├── api/
│   │   ├── completions.py           # POST /v1/chat/completions (cache, routing, SSE, accounting)
│   │   └── admin.py                 # /health, /metrics, /admin/circuits, /admin/stats, /admin/chaos
│   ├── routing/
│   │   ├── classifier.py            # ComplexityClassifier (heuristics + BGE prototype centroids)
│   │   └── router.py                # IntelligentRouter (auto vs X-Route-Tier override + model_chain)
│   ├── cache/
│   │   ├── embeddings.py            # EmbeddingService (fastembed ONNX singleton + asyncio.to_thread)
│   │   └── semantic_cache.py        # SemanticCache (RediSearch HNSW KNN + in-memory fallback)
│   ├── resilience/
│   │   ├── circuit_breaker.py       # CircuitBreakerManager (CLOSED/OPEN/HALF_OPEN, Redis + memory)
│   │   └── executor.py              # ResilientExecutor (timeouts, retries, fallback chains, LiteLLM/Mock)
│   ├── providers/
│   │   └── mock_provider.py         # MockProvider (latency simulation, fault injection, deterministic QA)
│   ├── accounting/
│   │   ├── pricing.py               # MODEL_PRICING_TABLE, compute_cost_usd(), tiktoken token counters
│   │   └── ledger.py                # AccountingLedger (async queue + SQLite WAL persistence + stats)
│   └── telemetry/
│       ├── tracing.py               # OpenTelemetry TracerProvider (Jaeger OTLP) + structlog trace_id
│       └── metrics.py               # Prometheus Counter/Gauge/Histogram definitions & helpers
├── benchmarks/
│   ├── generate_workload.py         # Generates the 150-prompt dataset (workload.jsonl)
│   ├── workload.jsonl               # 60 simple + 45 complex + 45 semantic-paraphrase prompts
│   ├── evaluator.py                 # Deterministic rubric scorer (0–100) + optional LLM judge
│   ├── run_benchmark.py             # Runs Baseline vs Gateway under Normal & 20% Chaos modes
│   └── results/
│       └── latest_benchmark.json    # Generated benchmark output consumed by the dashboard
├── dashboard/
│   └── app.py                       # Streamlit UI (Benchmarks, Live Traffic, Circuit/Chaos Controls)
├── tests/
│   ├── unit/
│   │   ├── test_pricing.py          # Pricing table lookup, USD math, tiktoken token counting
│   │   ├── test_router.py           # Simple vs complex routing + X-Route-Tier overrides
│   │   ├── test_semantic_cache.py   # Cosine math, hit/miss, system_prompt_hash & turn isolation
│   │   ├── test_circuit_breaker.py  # Lifecycle transitions, 4xx pass-through, sliding window, trip/reset
│   │   └── test_redis_backends.py   # Redis HNSW cache & Redis circuit breaker (with fake Redis client)
│   └── integration/
│       └── test_gateway_api.py      # Full FastAPI TestClient flows (headers, cache, fallback, SSE)
├── data/                            # SQLite databases (gateway_ledger.db, benchmark_*.db)
├── .env.example                     # Default environment variables template
├── pyproject.toml                   # Dependencies, pytest config, ruff lint rules
├── Makefile                         # install, run, dashboard, test, lint, benchmark, up/down
├── Dockerfile                       # Multi-stage Python 3.12 + uv image (API + dashboard)
└── docker-compose.yml               # Orchestrates redis-stack, jaeger, gateway, dashboard
```

---

## 3. How the Whole Project Connects

### 3.1 Module Dependency Architecture

```mermaid
flowchart TB
    Client["Client / Benchmark Runner / Streamlit UI"] -->|"HTTP / SSE"| API_C["app/api/completions.py"]
    Client -->|"HTTP Admin / Scrape"| API_A["app/api/admin.py"]
    Dash["dashboard/app.py"] -.->|"Fallback direct read"| SQLite[("data/gateway_ledger.db")]

    Main["app/main.py (create_app + lifespan)"] --> API_C
    Main --> API_A
    Main --> Tracing["app/telemetry/tracing.py"]

    API_C --> Router["app/routing/router.py"]
    API_C --> Cache["app/cache/semantic_cache.py"]
    API_C --> Exec["app/resilience/executor.py"]
    API_C --> Ledger["app/accounting/ledger.py"]
    API_C --> Pricing["app/accounting/pricing.py"]
    API_C --> Metrics["app/telemetry/metrics.py"]

    Router --> Classifier["app/routing/classifier.py"]
    Classifier --> Emb["app/cache/embeddings.py"]
    Classifier --> Pricing
    Cache --> Emb

    Exec --> CB["app/resilience/circuit_breaker.py"]
    Exec --> Mock["app/providers/mock_provider.py"]
    Exec --> LiteLLM["litellm.acompletion (Live Mode)"]
    Exec --> Metrics
    CB --> Metrics
    Mock --> Pricing

    API_A --> CB
    API_A --> Cache
    API_A --> Ledger
    API_A --> Mock
    API_A --> Metrics

    Cache --> Redis[("Redis Stack (RediSearch HNSW)")]
    CB --> Redis
    Ledger --> SQLite
    Tracing --> Jaeger[("Jaeger (OTLP gRPC :4317)")]
```

### 3.2 Startup & Lifespan Wiring (`app/main.py`)

When `create_app()` runs, all shared singletons are constructed once in `lifespan()` and stored on `app.state` so every HTTP handler accesses initialized, warmed-up services without per-request setup overhead:

1. **Logging & Tracing Initialization:**
   - `configure_logging(settings.log_level)` sets up `structlog` JSON rendering with `_inject_otel_trace_context`.
   - `configure_tracing(application, settings)` initializes OpenTelemetry `TracerProvider` and auto-instruments **FastAPI** and **Redis**.
   - Inside `lifespan()`, `attach_otlp_exporter()` attaches the `BatchSpanProcessor` + `OTLPSpanExporter` pointing at `OTEL_EXPORTER_OTLP_ENDPOINT` (e.g., Jaeger on `:4317`).
2. **Redis Connection (`_connect_redis`):**
   - Pings `settings.redis_url`. If unreachable and `redis_allow_in_memory_fallback=True`, returns `None` so both `SemanticCache` and `CircuitBreakerManager` operate in in-memory mode. Otherwise raises `RuntimeError`.
3. **Embedding & Classifier Warmup:**
   - `get_embedding_service(settings.embedding_model)` loads `BAAI/bge-small-en-v1.5` via `fastembed` and runs `warmup()` (`embed_sync("warmup")`) so the ONNX runtime is hot before serving traffic.
   - `ComplexityClassifier.warmup()` embeds `SIMPLE_PROTOTYPES` and `COMPLEX_PROTOTYPES` and caches their normalized mean centroids.
   - `IntelligentRouter` wraps `ComplexityClassifier` and `GatewaySettings`.
4. **Cache, Circuit Breaker, Executor & Ledger:**
   - `SemanticCache.initialize_index()` idempotently creates the RediSearch HNSW index `idx:semantic_cache` (or logs `in_memory`).
   - `CircuitBreakerManager`, `MockProvider`, and `ResilientExecutor` are wired together.
   - `AccountingLedger.initialize()` opens the SQLite database in `WAL` mode, creates `request_ledger`, and starts the background `ledger-writer` `asyncio.Task`.
5. **Graceful Shutdown:**
   - On exit, `lifespan()` awaits `ledger.close()` (draining the write queue), closes the Redis client, and flushes pending OpenTelemetry spans.

### 3.3 End-to-End Request Lifecycle (`POST /v1/chat/completions`)

Every chat completion request flows through `create_chat_completion()` in [app/api/completions.py](file:///home/light/Documents/project-ai-gateway/app/api/completions.py):

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as completions.py
    participant R as IntelligentRouter / Classifier
    participant SC as SemanticCache (Redis HNSW)
    participant CB as CircuitBreakerManager
    participant EX as ResilientExecutor
    participant P as MockProvider / LiteLLM
    participant L as AccountingLedger (SQLite Queue)

    C->>API: POST /v1/chat/completions (+ X-Route-Tier, X-Bypass-Cache, X-Inject-Fault)
    API->>R: route(payload, route_tier_header) [span: gateway.route_classify]
    R-->>API: RouteDecision(tier, model_chain, prompt_vector, scores)

    alt Cache eligible (not bypassed, temp <= 0.2, no tools)
        API->>SC: lookup(messages, query_vector=prompt_vector) [span: gateway.cache_lookup]
        SC-->>API: CacheLookupResult(hit, similarity, entry)
        alt Cache HIT
            API->>L: record_async(cost=0, saved_cost=computed)
            API-->>C: 200 JSON or SSE (_stream_cached_sse) + X-Gateway-Cache-Status: HIT
        end
    end

    API->>CB: get_status(primary_model) [span: gateway.circuit_check]
    alt stream == false
        API->>EX: execute(payload, tier, model_chain) [span: gateway.llm_invoke]
        loop For model in model_chain
            EX->>CB: allow_request(model)
            EX->>P: _invoke_single() with timeout & retries
            alt Success
                EX->>CB: record_success(model)
                EX-->>API: ExecutionResult
            else 4xx Client Error
                EX-->>API: raise ProviderCallError (HTTP 4xx, no circuit trip)
            else 429 / 5xx / Timeout
                EX->>CB: record_failure(model, exc)
            end
        end
        opt Cache eligible & content non-empty
            API->>SC: store(messages, CachedCompletion, query_vector) [span: gateway.cache_store]
        end
        API->>L: record_async(cost_usd, latency_ms, fallback_count)
        API-->>C: 200 JSON + X-Gateway-* headers
    else stream == true
        API->>EX: start_stream() (eagerly pulls 1st chunk for fallback safety)
        API-->>C: 200 text/event-stream (chunks yielded as SSE, finally: cache.store + ledger.record_async)
    end
```

---

## 4. Deep Dive Into Each Subsystem

### 4.1 Configuration & Model Identifiers (`app/config.py`)

`GatewaySettings` (`pydantic_settings.BaseSettings`) loads settings from environment variables and `.env` (case-insensitive):

- **Model Chains:**
  - `fast_chain` combines `FAST_MODEL` (`gpt-4o-mini`) + `FAST_FALLBACK_MODELS` (`gemini/gemini-2.5-flash,ollama/llama3.2`), deduplicated in order.
  - `frontier_chain` combines `FRONTIER_MODEL` (`gpt-4o`) + `FRONTIER_FALLBACK_MODELS` (`anthropic/claude-3-5-sonnet-20241022,gpt-4o-mini`).
- **Provider Parsing:**
  - `parse_provider_model(model_name)` splits LiteLLM-style names (`anthropic/claude-3-5-sonnet-20241022` → `("anthropic", "claude-3-5-sonnet-20241022")`) and infers bare names (`gpt-*` / `o1` / `o3` / `o4` → `openai`, `claude-*` → `anthropic`, `gemini-*` → `gemini`). This normalized `(provider, model)` tuple keys circuit breakers, admin endpoints, and metrics.

### 4.2 Schemas (`app/schemas.py`)

- **OpenAI Payloads:** `ChatMessage`, `ChatCompletionRequest` (extra fields allowed for OpenAI SDK compatibility), `ChatCompletionResponse`, `ChatCompletionChunk`.
- `extract_text_content()` normalizes both plain string `content` and multimodal `[{"type": "text", "text": "..."}]` blocks into plain text for token counting, classification, and embedding.
- **Admin & Ledger Schemas:** `HealthResponse`, `CircuitStateInfo`, `CircuitsResponse`, `CircuitActionResponse`, `CacheFlushResponse`, `LedgerEntry`, `StatsResponse`, `ChaosConfigRequest`, `ChaosConfigResponse`.

### 4.3 Two-Stage Complexity Routing (`app/routing/`)

- **`ComplexityClassifier` (`app/routing/classifier.py`):**
  1. `_score_heuristics(request)` starts from baseline `0.42` and adjusts based on:
     - Token length (`count_messages_tokens`): `< 45` (`-0.10`), `> 180` (`+0.18`), `> 500` (`+0.32`).
     - Code patterns (`_CODE_PATTERN` regex matching markdown fences, `def`, `async def`, `class`, `SELECT ... FROM`, `LEFT JOIN`, `GROUP BY`, `=>`, `{\n`): `+0.28`.
     - Tool calling (`request.tools` or `request.tool_choice`): `+0.30`.
     - Structured `json_schema` response format: `+0.22`.
     - Multi-turn conversation (`>= 4` non-system messages): `+0.18`.
     - `_COMPLEX_KEYWORDS` (e.g., `architect`, `trade-off`, `debug`, `sql`, `race condition`, `cap theorem`): `+0.20` plus `+0.08` per extra keyword (capped at `+0.38`).
     - `_SIMPLE_KEYWORDS` (only applied if no complex keywords hit, e.g., `sentiment`, `extract`, `convert to json`, `capital of`, `what does http`): `-0.22` to `-0.30`.
  2. **Semantic Centroid Scoring:** Embeds `build_cache_query_text(request.messages)` once into `prompt_vector`, computes `diff = cosine(prompt, complex_centroid) - cosine(prompt, simple_centroid)`, and maps it to `semantic_score = clamp(0.5 + 3.0 * diff, 0.0, 1.0)`.
  3. **Final Tier:** `combined = 0.62 * heuristic_score + 0.38 * semantic_score`. If `combined >= threshold` (default `0.48`), returns `"frontier"`, else `"fast"`.
- **`IntelligentRouter` (`app/routing/router.py`):**
  - Always runs `classifier.classify(request)` (so `prompt_vector` and diagnostic scores are populated), then checks `X-Route-Tier`: if `"fast"` or `"frontier"`, overrides the tier (`overridden=True`); otherwise uses the classifier's tier (`"auto"`). Returns `RouteDecision(tier, model_chain, classification, overridden)`.

### 4.4 Embedding & Semantic Cache (`app/cache/`)

- **`EmbeddingService` (`app/cache/embeddings.py`):**
  - Wraps `fastembed.TextEmbedding("BAAI/bge-small-en-v1.5")` with a `threading.Lock` for lazy thread-safe initialization.
  - All vectors are L2-normalized `np.float32` arrays (384 dimensions).
  - Async callers use `embed()` / `embed_batch()`, which offload CPU-bound ONNX inference to a worker thread via `asyncio.to_thread()`.
- **`SemanticCache` (`app/cache/semantic_cache.py`):**
  - **Eligibility (`_is_cache_eligible` in `completions.py`):** Bypassed if `X-Bypass-Cache: true`, `temperature > cache_max_temperature` (default `0.2`), or `tools` / `tool_choice` are set.
  - **Cache Key Isolation:**
    - `compute_system_prompt_hash(messages)`: SHA-256 (first 24 hex chars) of all `system`/`developer` messages. Different system prompts never collide.
    - `build_cache_query_text(messages)`: Returns normalized non-system text and `turn_count` so single-turn and multi-turn conversations are isolated.
  - **Redis Stack HNSW Schema:**
    - Fields: `TagField("system_prompt_hash")`, `TagField("turn_count")`, `NumericField("created_at")`, and `VectorField("vector", "HNSW", {"TYPE": "FLOAT32", "DIM": 384, "DISTANCE_METRIC": "COSINE", "M": 16, "EF_CONSTRUCTION": 200})`.
    - Lookup executes RediSearch KNN (`dialect(2)`):
      `(@system_prompt_hash:{<hash>} @turn_count:{<turns>})=>[KNN 1 @vector $query_vec AS vector_distance]`
    - Converts Redis cosine distance to similarity (`1.0 - distance`) and treats `similarity >= 0.92` (`cache_similarity_threshold`) as a HIT.
    - Stored hashes expire automatically after `cache_ttl_seconds` (default `3600s`) via Redis `EXPIRE` in a transaction pipeline.
  - **In-Memory Fallback:** Scans `self._memory_entries`, purges expired keys, filters by `system_prompt_hash` and `turn_count`, and computes `cosine_similarity`.

### 4.5 Distributed Circuit Breakers, Resilient Executor & Mock Provider

- **`CircuitBreakerManager` (`app/resilience/circuit_breaker.py`):**
  - Redis keys per `(provider, model)`:
    - `cb:{provider}:{model}:state` (Hash: `state`, `opened_at`, `last_error`)
    - `cb:{provider}:{model}:failures` (Sorted Set storing `{ts}:{uuid}` scored by timestamp for sliding-window pruning via `zremrangebyscore`)
    - `cb:{provider}:{model}:probe_lock` (String key set with `SET ... NX EX` so only **one** worker probes a `HALF_OPEN` circuit)
  - **State Machine:**
    - `CLOSED`: Requests allowed. Failures inside `window_seconds` (`60s`) accumulate; hitting `failure_threshold` (`5`) transitions to `OPEN` and emits `gateway_circuit_trips_total`.
    - `OPEN`: Requests short-circuit immediately (`allow_request` returns `(False, False)`). Once `now - opened_at >= cooldown_seconds` (`30s`), the first caller acquiring `probe_lock` transitions the circuit to `HALF_OPEN` and returns `(True, True)`.
    - `HALF_OPEN`: Only the probe request runs (other concurrent callers are rejected until probe completes). Success → `CLOSED` (clears failures); failure → immediately re-opens (`OPEN`) and resets cooldown.
  - **`is_circuit_tripping_error(exc)`:** Returns `False` for client errors (`400`, `401`, `403`, `404`, `422` or matching LiteLLM/OpenAI exception names) and `True` for `429`, `5xx`, timeouts, and connection errors.

- **`ResilientExecutor` (`app/resilience/executor.py`):**
  - Iterates through `model_chain`:
    1. Calls `circuit_breaker.allow_request(full_model)`. If `OPEN`, logs `circuit_short_circuit`, increments `fallback_count`, and moves to the next model immediately.
    2. Runs up to `max_retries_per_model` retries (`0` retries if `is_probe=True`), wrapped in `asyncio.wait_for(..., timeout=request_timeout_seconds)`.
    3. Routes to `MockProvider` when `GATEWAY_MOCK_MODE=true`, or `litellm.acompletion(..., num_retries=0)` when `false` (retries/fallbacks are owned by the gateway, not LiteLLM).
    4. In `start_stream()`, pulls the first chunk via `anext(raw_iter)` **before** returning `StreamSession`, ensuring upstream errors on stream open still fall back transparently. Mid-stream failures record circuit failure in `_wrapped_stream()`.
    5. If all models in `model_chain` fail or are `OPEN`, raises `AllProvidersFailedError` → HTTP `503`.

- **`MockProvider` (`app/providers/mock_provider.py`):**
  - Simulates Gaussian latencies (`~180ms` for fast models, `~950ms` for frontier models) scaled by `GATEWAY_MOCK_LATENCY_SCALE`.
  - Supports targeted fault injection via `X-Inject-Fault`:
    - Unscoped: `rate_limit` (429), `timeout` (504), `server_error` (503) trigger on `attempt_index == 0` so fallback succeeds on attempt 1; `bad_request` (400) triggers immediately.
    - Targeted (`<target>:<fault>`): matches `all`, `*`, provider (e.g., `openai`), bare model (e.g., `gpt-4o`), or full model.
  - Global `chaos_rate` randomly injects `rate_limit` / `timeout` / `server_error` on primary OpenAI models (`gpt-4o`, `gpt-4o-mini`) so fallback chains get exercised under chaos tests.
  - `_generate_response()` produces deterministic, rubric-valid responses for sentiment, entity extraction, JSON formatting, short Q&A, SQL debugging, Python debugging, architecture trade-offs, and math problems.

### 4.6 Cost Accounting & Telemetry

- **Pricing & Token Counting (`app/accounting/pricing.py`):**
  - `MODEL_PRICING_TABLE` (`PRICING_VERSION = "2026-11-v1"`) defines USD per 1M input/output tokens (e.g., `gpt-4o-mini` `$0.15/$0.60`, `gpt-4o` `$2.50/$10.00`, `anthropic/claude-3-5-sonnet-20241022` `$3.00/$15.00`, `ollama/llama3.2` `$0.00/$0.00`).
  - `count_tokens()` and `count_messages_tokens()` use `tiktoken` (falling back to `o200k_base` / `cl100k_base` / 4-chars-per-token offline).
- **Async SQLite Ledger (`app/accounting/ledger.py`):**
  - `record_async(LedgerEntry)` uses `self._queue.put_nowait(entry)` (non-blocking) and a background `_writer_loop()` inserts & commits to `request_ledger` in SQLite (`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`).
  - `get_stats()` and `get_recent_entries()` call `await ledger.flush()` (`await self._queue.join()`) first so `/admin/stats` and `/admin/ledger` always reflect the latest requests.
  - On semantic cache **HIT**, `cost_usd = 0.0` and `saved_cost_usd = compute_cost_usd(cached.model, prompt_tokens, completion_tokens)`.
- **Prometheus Metrics (`app/telemetry/metrics.py`):**
  - `gateway_requests_total` (`tier`, `model`, `cache_status`, `status`)
  - `gateway_request_latency_seconds` (`tier`, `cache_status`)
  - `gateway_cost_usd_total` (`tier`, `model`) & `gateway_saved_cost_usd_total` (`reason`: `cache_hit` / `tier_routing`)
  - `gateway_tokens_total` (`model`, `token_type`)
  - `gateway_cache_events_total` (`status`)
  - `gateway_circuit_state` (`provider`, `model` — `0=CLOSED`, `1=HALF_OPEN`, `2=OPEN`) & `gateway_circuit_trips_total`
  - `gateway_fallbacks_total` (`tier`, `from_model`, `to_model`)
- **OpenTelemetry & Structlog (`app/telemetry/tracing.py`):**
  - Every `POST /v1/chat/completions` request gets a root FastAPI span plus child spans: `gateway.route_classify`, `gateway.cache_lookup`, `gateway.circuit_check`, `gateway.llm_invoke`, and `gateway.cache_store`.
  - `_inject_otel_trace_context` adds `trace_id` and `span_id` to all `structlog` JSON log lines, and `get_current_trace_id()` stores the same `trace_id` in each SQLite `LedgerEntry` so logs, traces (Jaeger), and billing rows correlate 1-to-1.

### 4.7 Admin & Control Endpoints (`app/api/admin.py`)

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/health` | `GET` | Checks Redis ping + SQLite status; returns mode, backend, embedding model, and chaos rate |
| `/metrics` | `GET` | Prometheus text exposition endpoint |
| `/admin/circuits` | `GET` | Live state (`CLOSED`/`OPEN`/`HALF_OPEN`), failure counts, and cooldowns for all configured models |
| `/admin/circuits/reset` | `POST` | Resets one (`?model=...`) or all circuits to `CLOSED` |
| `/admin/circuits/{provider}/{model_name}/reset` | `POST` | Resets a specific `(provider, model)` circuit |
| `/admin/circuits/{provider}/{model_name}/trip` | `POST` | Manually trips a specific circuit to `OPEN` for chaos testing |
| `/admin/stats` | `GET` | Flushes ledger queue and returns aggregated KPIs (`StatsResponse`) |
| `/admin/ledger` | `GET` | Flushes ledger queue and returns newest `LedgerEntry` rows (`?limit=100`) |
| `/admin/cache/flush` | `POST` | Deletes all `semcache:*` entries while keeping the RediSearch index intact |
| `/admin/chaos` | `GET`/`POST` | Reads or updates `mock_provider.chaos_rate` live (when `GATEWAY_MOCK_MODE=true`) |

---

## 5. Benchmarks, Dashboard & Test Suite

### 5.1 Benchmark Harness (`benchmarks/`)
- **`generate_workload.py`** creates `benchmarks/workload.jsonl` with **150 prompts**:
  - 60 Simple (`sentiment`, `entity_extraction`, `json_format`, `short_qa`)
  - 45 Complex (`sql_debug`, `python_debug`, `architecture_math`)
  - 45 Semantic Paraphrases (30 Simple + 15 Complex rewordings of originals)
- **`run_benchmark.py`** executes 4 modes in-process via `httpx.ASGITransport(app=app)` (with `create_app`):
  1. `Baseline (Direct Frontier)`: Direct `MockProvider` calls to `gpt-4o`, 0% chaos.
  2. `Baseline (Chaos 20%)`: Direct `MockProvider` calls to `gpt-4o`, 20% chaos.
  3. `Gateway (Normal)`: Full gateway (`FastAPI` + routing + cache + breakers), 0% chaos; runs Phase 1 (105 originals) then Phase 2 (45 paraphrases) to measure cache recall and false positives.
  4. `Gateway (Chaos 20%)`: Full gateway with 20% chaos on primary OpenAI models (`circuit_failure_threshold=4`, `max_retries_per_model=0`).
- **`evaluator.py`** scores every response `0–100` against deterministic rubrics (`sentiment`, `json_fields`, `entities`, `contains_all`, `contains_any`), and writes `benchmarks/results/latest_benchmark.json`.

### 5.2 Streamlit Dashboard (`dashboard/app.py`)
Connects to `GATEWAY_URL` (`http://localhost:8000`) and reads `BENCHMARK_RESULTS_PATH` + `SQLITE_DB_PATH`:
1. **📊 Benchmark Proof:** Visualizes `latest_benchmark.json` (p50/p95/p99 latency, $/1k requests, cache hit & false positive rates, failure rate under chaos, quality & routing accuracy).
2. **🚦 Live Traffic & Routing:** Polls `/admin/stats` and `/admin/ledger` (falling back to direct read-only SQLite queries via `_load_sqlite_fallback()` if the API is offline).
3. **🛡️ Circuit Breakers & Chaos Controls:** Live circuit badges, one-click *Simulate Outage* / *Reset*, *Mock Chaos Rate* slider, *Flush Semantic Cache*, and an interactive form to send live test prompts with custom `X-Route-Tier`, `X-Bypass-Cache`, and `X-Inject-Fault` headers.

### 5.3 Test Suite (`tests/`)
- **Unit Tests (`tests/unit/`):**
  - `test_pricing.py`: Pricing resolution with/without provider prefixes, exact USD calculation, `tiktoken` counts.
  - `test_router.py`: Verifies simple vs. complex classification and `X-Route-Tier` header overrides.
  - `test_semantic_cache.py`: Cosine math, paraphrase hits, threshold misses, system-prompt hash & turn-count isolation.
  - `test_circuit_breaker.py`: `CLOSED → OPEN → HALF_OPEN → CLOSED` lifecycle with a controllable fake clock, 4xx non-tripping behavior, sliding-window expiry, manual trip/reset.
  - `test_redis_backends.py`: Tests Redis HNSW index creation/KNN lookup/flush and Redis `SET NX`/sorted-set circuit transitions using an in-process async fake Redis backend.
- **Integration Tests (`tests/integration/test_gateway_api.py`):**
  - Exercises the full FastAPI app via `TestClient`: diagnostic headers, paraphrase cache hits & `X-Bypass-Cache`, fault injection fallback + circuit tripping, `400 bad_request` non-tripping, and SSE streaming (miss + fallback + cached SSE hit).

---

## 6. Quick Developer Workflows

### Local Run & Verification
```bash
make install      # Sync dependencies (including dev + dashboard) with uv
make test         # Run unit + integration pytest suite
make lint         # Run ruff linter across app, benchmarks, dashboard, tests
make run          # Start FastAPI gateway on http://localhost:8000 (mock mode by default)
make dashboard    # Start Streamlit dashboard on http://localhost:8501
make benchmark    # Generate benchmarks/results/latest_benchmark.json
```

### Full Stack with Docker Compose
```bash
cp .env.example .env
make up           # Starts redis-stack (:6379), jaeger (:16686), gateway (:8000), dashboard (:8501)
```

### Switching to Live LLM Providers
Set `GATEWAY_MOCK_MODE=false` and supply provider keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) in `.env`. `ResilientExecutor` automatically switches from `MockProvider` to `litellm.acompletion()`.

### Common Extension Points
- **Add or change model tiers/fallbacks:** Edit `FAST_MODEL`, `FAST_FALLBACK_MODELS`, `FRONTIER_MODEL`, `FRONTIER_FALLBACK_MODELS` in `.env` and add pricing entries in `MODEL_PRICING_TABLE` ([app/accounting/pricing.py](file:///home/light/Documents/project-ai-gateway/app/accounting/pricing.py)).
- **Tune routing accuracy:** Adjust `_SIMPLE_KEYWORDS`, `_COMPLEX_KEYWORDS`, `SIMPLE_PROTOTYPES`, `COMPLEX_PROTOTYPES`, or heuristic weights in [app/routing/classifier.py](file:///home/light/Documents/project-ai-gateway/app/routing/classifier.py), or tune `ROUTER_COMPLEXITY_THRESHOLD` (`0.48`).
- **Adjust cache sensitivity:** Modify `CACHE_SIMILARITY_THRESHOLD` (`0.92`), `CACHE_TTL_SECONDS` (`3600`), or `CACHE_MAX_TEMPERATURE` (`0.2`).
