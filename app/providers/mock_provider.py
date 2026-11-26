"""Deterministic mock & chaos LLM provider for zero-cost testing and benchmarking."""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from app.accounting.pricing import count_messages_tokens, count_tokens
from app.config import parse_provider_model
from app.resilience.circuit_breaker import ProviderCallError
from app.schemas import ChatMessage, extract_text_content


@dataclass
class MockCompletionResult:
    """Normalized mock completion output."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class MockProvider:
    """Simulates Tier 1 (~180ms) and Tier 2 (~950ms) LLMs with deterministic responses and fault injection."""

    def __init__(
        self,
        *,
        chaos_rate: float = 0.0,
        latency_scale: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.chaos_rate = chaos_rate
        self.latency_scale = latency_scale
        self._rng = random.Random(seed)

    def _is_frontier_model(self, full_model: str) -> bool:
        lower = full_model.lower()
        return any(k in lower for k in ("gpt-4o", "claude-3-5-sonnet", "gemini-2.5-pro", "gpt-4.1")) and "mini" not in lower

    async def _simulate_latency(self, full_model: str) -> None:
        if self.latency_scale <= 0:
            return
        if self._is_frontier_model(full_model):
            delay = max(0.30, self._rng.gauss(0.95, 0.12))
        else:
            delay = max(0.05, self._rng.gauss(0.18, 0.03))
        await asyncio.sleep(delay * self.latency_scale)

    def _maybe_inject_fault(
        self,
        *,
        full_model: str,
        attempt_index: int,
        inject_fault: str | None,
    ) -> None:
        provider, bare_model = parse_provider_model(full_model)

        if inject_fault:
            spec = inject_fault.strip().lower()
            target: str | None = None
            fault_kind = spec
            if ":" in spec:
                target, fault_kind = spec.split(":", 1)

            should_trigger = False
            if target is None:
                should_trigger = attempt_index == 0 or fault_kind == "bad_request"
            elif target in ("all", "*", provider, bare_model.lower(), full_model.lower()):
                should_trigger = True

            if should_trigger:
                self._raise_fault(fault_kind, full_model)

        # Global chaos mode targets primary OpenAI endpoints so fallback chains prove resilience
        if (
            self.chaos_rate > 0.0
            and provider == "openai"
            and bare_model in ("gpt-4o", "gpt-4o-mini")
            and self._rng.random() < self.chaos_rate
        ):
            fault_kind = self._rng.choice(["rate_limit", "timeout", "server_error"])
            self._raise_fault(fault_kind, full_model)

    def _raise_fault(self, fault_kind: str, full_model: str) -> None:
        if fault_kind == "timeout":
            raise ProviderCallError(
                f"Simulated upstream timeout calling {full_model}",
                status_code=504,
                error_type="timeout",
            )
        if fault_kind == "rate_limit":
            raise ProviderCallError(
                f"Simulated 429 rate limit exceeded on {full_model}",
                status_code=429,
                error_type="rate_limit",
            )
        if fault_kind == "bad_request":
            raise ProviderCallError(
                f"Simulated 400 invalid request payload for {full_model}",
                status_code=400,
                error_type="bad_request",
            )
        raise ProviderCallError(
            f"Simulated 503 upstream error from {full_model}",
            status_code=503,
            error_type="server_error",
        )

    async def complete(
        self,
        *,
        full_model: str,
        messages: Sequence[ChatMessage],
        attempt_index: int = 0,
        inject_fault: str | None = None,
    ) -> MockCompletionResult:
        """Simulate an async non-streaming LLM completion."""
        self._maybe_inject_fault(
            full_model=full_model,
            attempt_index=attempt_index,
            inject_fault=inject_fault,
        )
        await self._simulate_latency(full_model)
        content = self._generate_response(messages, full_model)
        prompt_tokens = count_messages_tokens(messages, full_model)
        completion_tokens = max(1, count_tokens(content, full_model))
        return MockCompletionResult(
            content=content,
            model=full_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def stream(
        self,
        *,
        full_model: str,
        messages: Sequence[ChatMessage],
        attempt_index: int = 0,
        inject_fault: str | None = None,
    ) -> AsyncIterator[str]:
        """Simulate an async streaming LLM completion yielding text chunks."""
        self._maybe_inject_fault(
            full_model=full_model,
            attempt_index=attempt_index,
            inject_fault=inject_fault,
        )
        await self._simulate_latency(full_model)
        content = self._generate_response(messages, full_model)
        words = content.split(" ")
        chunk_size = max(1, min(4, len(words)))
        for idx in range(0, len(words), chunk_size):
            piece = " ".join(words[idx : idx + chunk_size])
            if idx + chunk_size < len(words):
                piece += " "
            yield piece
            if self.latency_scale > 0:
                await asyncio.sleep(0.008 * self.latency_scale)

    def _generate_response(self, messages: Sequence[ChatMessage], full_model: str) -> str:
        """Generate deterministic, rubric-accurate output for varied prompt categories."""
        user_messages = [extract_text_content(m.content) for m in messages if m.role == "user"]
        prompt = user_messages[-1].strip() if user_messages else ""
        lower = prompt.lower()

        # 1. Sentiment classification
        if any(k in lower for k in ("sentiment", "classify the review", "tone of this feedback", "positive, negative, or neutral")):
            return self._solve_sentiment(prompt)

        # 2. Entity extraction (use word boundary for 'ner' to avoid matching 'owner')
        if re.search(r"\b(extract|entities|ner)\b", lower) or any(
            k in lower for k in ("pull out the company", "identify the person")
        ):
            return self._solve_entities(prompt)

        # 3. JSON formatting / conversion
        if any(
            k in lower
            for k in (
                "convert to json",
                "format as json",
                "return valid json",
                "valid json object",
                "json object",
                "format the following fields as a json",
            )
        ):
            return self._solve_json_format(prompt)

        # 4. Short factual Q&A (check exact Q&A topics before broad architectural keywords like 'redis')
        qa = self._solve_short_qa(lower)
        if qa is not None:
            return qa

        # 5. SQL debugging / optimization (word-boundary 'sql' to avoid 'postgresql')
        if re.search(r"\bsql\b", lower) or ("select " in lower and ("from " in lower or "join " in lower)):
            return self._solve_sql_debug(prompt)

        # 6. Python debugging / code analysis
        if any(k in lower for k in ("def ", "python", "async def", "debug this", "fix this code", "bug in")):
            return self._solve_python_debug(prompt)

        # 7. Architecture / system design / trade-offs
        if any(k in lower for k in ("architect", "system design", "trade-off", "tradeoff", "scale", "distributed", "cap theorem", "kafka", "sharding")):
            return self._solve_architecture(prompt)

        # 8. Math / multi-step logic
        if any(k in lower for k in ("calculate", "compute", "work out", "how many", "probability", "step-by-step", "solve", "total cost", "percentage", "train")):
            return self._solve_math_logic(prompt)

        return (
            f"Processed request cleanly via {full_model}. "
            f"Summary: {prompt[:160]}"
        )

    def _solve_sentiment(self, prompt: str) -> str:
        lower = prompt.lower()
        positive_cues = ("love", "amazing", "excellent", "fast", "great", "smooth", "fantastic", "happy", "impressed", "reliable", "best")
        negative_cues = ("terrible", "broken", "crash", "slow", "refund", "awful", "hate", "buggy", "useless", "worst", "disappointed", "failed")
        pos = sum(1 for w in positive_cues if w in lower)
        neg = sum(1 for w in negative_cues if w in lower)
        label = "Positive" if pos > neg else ("Negative" if neg > pos else "Neutral")
        if "json" in lower:
            return json.dumps({"sentiment": label})
        return label

    def _solve_entities(self, prompt: str) -> str:
        # Extract quoted or target body after ':' if present
        body = prompt.split(":", 1)[-1] if ":" in prompt else prompt
        emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", body)
        amounts = re.findall(r"\$[0-9,]+(?:\.[0-9]+)?", body)
        dates = re.findall(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b", body)
        # Capitalized multi-word or single proper nouns (excluding common sentence starters)
        stopwords = {"Extract", "Identify", "Pull", "List", "The", "On", "In", "At", "From", "Please", "Return", "JSON", "Entities"}
        proper = [
            m for m in re.findall(r"\b[A-Z][a-zA-Z0-9&.-]+(?:\s+[A-Z][a-zA-Z0-9&.-]+)*\b", body)
            if m not in stopwords
        ]
        return json.dumps(
            {
                "entities": list(dict.fromkeys(proper)),
                "emails": emails,
                "amounts": amounts,
                "dates": dates,
            }
        )

    def _solve_json_format(self, prompt: str) -> str:
        body = prompt.split(":", 1)[-1].strip() if ":" in prompt else prompt
        pairs: dict[str, Any] = {}
        for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_ ]*)\s*[:=]\s*([^,;\n]+)", body):
            key = match.group(1).strip().lower().replace(" ", "_")
            val_raw = match.group(2).strip().strip(".")
            if val_raw.isdigit():
                pairs[key] = int(val_raw)
            else:
                try:
                    pairs[key] = float(val_raw)
                except ValueError:
                    pairs[key] = val_raw
        if not pairs:
            pairs = {"status": "ok", "summary": body[:120]}
        return json.dumps(pairs)

    def _solve_sql_debug(self, prompt: str) -> str:
        lower = prompt.lower()
        issues: list[str] = []
        if "select *" in lower or "group by" in lower:
            issues.append("non-aggregated columns must appear in GROUP BY or use aggregate functions")
        if "null" in lower or "= null" in lower:
            issues.append("use IS NULL / IS NOT NULL instead of = NULL or != NULL")
        if "join" in lower and "where" in lower:
            issues.append("filtering a LEFT JOIN table in WHERE turns it into an INNER JOIN; move the predicate into ON")
        if "index" in lower or "slow" in lower or "like '%" in lower:
            issues.append("leading wildcard LIKE '%term' prevents B-tree index usage; use trigram/GIN or full-text search")
        if not issues:
            issues.append("add explicit column projections, parameterized bindings, and composite indexing on filter/join keys")

        return (
            "Root Cause Analysis:\n"
            + "\n".join(f"- {issue}" for issue in issues)
            + "\n\nRecommended Fix:\n```sql\n"
            "SELECT u.id, u.email, COUNT(o.id) AS order_count\n"
            "FROM users u\n"
            "LEFT JOIN orders o ON o.user_id = u.id AND o.status = 'completed'\n"
            "WHERE u.deleted_at IS NULL\n"
            "GROUP BY u.id, u.email;\n```"
        )

    def _solve_python_debug(self, prompt: str) -> str:
        lower = prompt.lower()
        if "=[]" in lower.replace(" ", "") or "mutable" in lower:
            diagnosis = "Mutable default argument (`items=[]`) is shared across function calls."
            fix = "def append_item(item, items=None):\n    if items is None:\n        items = []\n    items.append(item)\n    return items"
        elif "time.sleep" in lower or "requests.get" in lower or "async def" in lower:
            diagnosis = "Blocking synchronous I/O inside an async coroutine stalls the event loop."
            fix = "async def fetch_data(client):\n    resp = await client.get('https://api.example.com/data')\n    return resp.json()"
        elif "race" in lower or "lock" in lower or "thread" in lower:
            diagnosis = "Unsynchronized shared state mutation causes a race condition; protect with asyncio.Lock / threading.Lock."
            fix = "async with lock:\n    counter += 1"
        else:
            diagnosis = "Missing boundary check / error handling and off-by-one indexing."
            fix = "def safe_get(items, index, default=None):\n    if 0 <= index < len(items):\n        return items[index]\n    return default"

        return f"Diagnosis: {diagnosis}\n\nFixed Python Code:\n```python\n{fix}\n```"

    def _solve_architecture(self, prompt: str) -> str:
        lower = prompt.lower()
        return (
            "Architectural Trade-off Analysis:\n"
            "1. Consistency vs. Availability (CAP/PACELC): Choose quorum writes with read-your-writes session consistency "
            "for financial/control-plane state, and eventual consistency with idempotent consumers for high-throughput telemetry.\n"
            "2. Latency vs. Durability: Decouple synchronous request paths from heavy persistence using bounded queues, "
            "write-ahead logs, and asynchronous workers with backpressure.\n"
            "3. Resilience & Isolation: Apply per-dependency circuit breakers, jittered exponential backoff, "
            "bulkhead thread/connection pools, and multi-region or multi-provider fallback chains.\n"
            "4. Caching & Partitioning: Partition hot keys consistently, enforce TTLs + negative caching, "
            "and monitor p95/p99 tail latency rather than averages."
            + (f"\nContext addressed: {prompt[:120]}" if lower else "")
        )

    def _solve_math_logic(self, prompt: str) -> str:
        nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", prompt)]
        lower = prompt.lower()
        if ("percent" in lower or "%" in lower) and len(nums) >= 2:
            base, pct = nums[0], nums[1]
            is_reduction = any(
                w in lower for w in ("discount", "decrease", "save", "reduce", "drop")
            )
            val = base * (1.0 - pct / 100.0) if is_reduction else base * (pct / 100.0)
            return f"Step-by-step calculation:\n1. Base value = {base}, rate = {pct}%.\n2. Computed result = {val:.2f}."
        if any(w in lower for w in ("per", "each", "rate", "rps")) and len(nums) >= 2:
            product = nums[0] * nums[1]
            return f"Step-by-step calculation:\n1. Multiply {nums[0]} by {nums[1]}.\n2. Final answer: {product:g}."
        if len(nums) >= 2:
            total = sum(nums)
            return f"Step-by-step reasoning:\n1. Inputs identified: {nums}.\n2. Aggregated sum = {total:g}."
        return "Step-by-step reasoning:\n1. Define variables and constraints.\n2. Verify boundary conditions and solve deterministically."

    def _solve_short_qa(self, lower: str) -> str | None:
        if "redis" in lower and "ttl" in lower:
            return "Redis TTL (Time To Live) specifies how many seconds remain before a key automatically expires and is evicted."
        qa_map = {
            "http 429": "HTTP 429 Too Many Requests indicates the client has exceeded the server's rate limit; respect the Retry-After header with exponential backoff.",
            "http status code 429": "HTTP 429 Too Many Requests indicates the client has exceeded the server's rate limit; respect the Retry-After header with exponential backoff.",
            "http 503": "HTTP 503 Service Unavailable means the upstream server is temporarily overloaded or down for maintenance.",
            "http status code 503": "HTTP 503 Service Unavailable means the upstream server is temporarily overloaded or down for maintenance.",
            "cosine similarity": "Cosine similarity measures the cosine of the angle between two vectors, ranging from -1 to 1 (1 means identical direction).",
            "hnsw": "HNSW (Hierarchical Navigable Small World) is a graph-based approximate nearest neighbor index offering sub-linear vector search with high recall.",
            "circuit breaker": "A circuit breaker prevents cascading failures by short-circuiting calls to an unhealthy dependency after repeated errors and probing recovery after a cooldown.",
            "idempotency": "Idempotency guarantees that executing an operation multiple times produces the same system state as executing it once.",
            "opentelemetry": "OpenTelemetry is a vendor-neutral observability framework for generating and exporting distributed traces, metrics, and logs.",
            "capital of france": "Paris.",
            "capital of japan": "Tokyo.",
            "boiling point of water": "100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure (1 atm).",
            "speed of light": "Approximately 299,792,458 meters per second in a vacuum.",
            "tcp vs udp": "TCP is connection-oriented with reliable ordered delivery; UDP is connectionless with lower latency and no delivery guarantees.",
        }
        for key, answer in qa_map.items():
            if key in lower:
                return answer
        return None
