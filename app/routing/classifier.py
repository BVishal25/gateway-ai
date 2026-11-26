"""Two-stage prompt complexity classifier (fast heuristics + semantic prototype centroids)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.accounting.pricing import count_messages_tokens
from app.cache.embeddings import EmbeddingService, cosine_similarity, normalize_vector
from app.cache.semantic_cache import build_cache_query_text
from app.schemas import ChatCompletionRequest, extract_text_content

SIMPLE_PROTOTYPES = [
    "Classify the sentiment of this customer review as Positive, Negative, or Neutral.",
    "Extract the company names, dates, and email addresses from this sentence.",
    "Convert the following key-value text into a valid JSON object.",
    "What is the capital of France? Answer concisely.",
    "Summarize this short paragraph in one sentence.",
    "Translate this short phrase into Spanish.",
    "What does HTTP 429 mean? Keep it brief.",
]

COMPLEX_PROTOTYPES = [
    "Debug this SQL query with a LEFT JOIN and GROUP BY that returns incorrect counts and suggest optimal indexes.",
    "Fix the race condition and blocking I/O bug in this asynchronous Python function and explain why it fails under load.",
    "Design a distributed rate-limiting and circuit-breaker architecture across multiple regions and analyze CAP theorem trade-offs.",
    "Prove step-by-step why this dynamic programming recurrence runs in O(n log n) time and handle edge cases.",
    "Analyze the latency vs durability trade-offs between Kafka partitioning, Redis Streams, and Postgres outbox patterns.",
    "Solve this multi-step probability and conditional expectation problem with full step-by-step reasoning.",
]

_SIMPLE_KEYWORDS = (
    "sentiment",
    "classify",
    "extract",
    "entities",
    "convert to json",
    "format as json",
    "return valid json",
    "summarize",
    "translate",
    "positive, negative, or neutral",
    "yes or no",
    "short answer",
    "capital of",
    "what is the",
    "what does http",
)

_COMPLEX_KEYWORDS = (
    "architect",
    "system design",
    "trade-off",
    "tradeoff",
    "prove",
    "debug",
    "step-by-step",
    "step by step",
    "refactor",
    "optimize",
    "race condition",
    "deadlock",
    "distributed",
    "cap theorem",
    "sharding",
    "probability",
    "algorithm",
    "root cause",
    "explain why",
    "fix this code",
    "sql",
    "analyze",
)

_CODE_PATTERN = re.compile(
    r"(```|\bdef\s+\w+|\basync\s+def\b|\bclass\s+\w+|\bSELECT\b.*\bFROM\b|\bLEFT\s+JOIN\b|\bGROUP\s+BY\b|=>|\{\s*\n)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass
class ClassificationResult:
    """Output of the two-stage complexity classifier."""

    tier: Literal["fast", "frontier"]
    complexity_score: float
    heuristic_score: float
    semantic_score: float
    signals: list[str]
    reason: str
    prompt_vector: np.ndarray | None = None


class ComplexityClassifier:
    """Combines sub-millisecond heuristics with embedding centroid similarity."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        threshold: float = 0.48,
    ) -> None:
        self.embeddings = embedding_service
        self.threshold = threshold
        self._simple_centroid: np.ndarray | None = None
        self._complex_centroid: np.ndarray | None = None

    def warmup(self) -> None:
        """Pre-compute normalized Simple and Complex prototype centroids."""
        if self._simple_centroid is not None and self._complex_centroid is not None:
            return
        simple_vecs = self.embeddings.embed_batch_sync(SIMPLE_PROTOTYPES)
        complex_vecs = self.embeddings.embed_batch_sync(COMPLEX_PROTOTYPES)
        self._simple_centroid = normalize_vector(np.mean(simple_vecs, axis=0))
        self._complex_centroid = normalize_vector(np.mean(complex_vecs, axis=0))

    async def classify(self, request: ChatCompletionRequest) -> ClassificationResult:
        """Score request complexity and return Tier 1 ('fast') or Tier 2 ('frontier')."""
        heuristic_score, signals = self._score_heuristics(request)
        query_text, _ = build_cache_query_text(request.messages)

        prompt_vector: np.ndarray | None = None
        semantic_score = 0.5
        if query_text:
            if self._simple_centroid is None or self._complex_centroid is None:
                self.warmup()
            prompt_vector = await self.embeddings.embed(query_text)
            assert self._simple_centroid is not None and self._complex_centroid is not None
            sim_simple = cosine_similarity(prompt_vector, self._simple_centroid)
            sim_complex = cosine_similarity(prompt_vector, self._complex_centroid)
            diff = sim_complex - sim_simple
            semantic_score = _clamp(0.5 + 3.0 * diff, 0.0, 1.0)
            signals.append(f"sem_diff:{diff:+.3f}")

        combined = _clamp(0.62 * heuristic_score + 0.38 * semantic_score, 0.0, 1.0)
        tier: Literal["fast", "frontier"] = "frontier" if combined >= self.threshold else "fast"
        reason = ", ".join(signals) if signals else "baseline"

        return ClassificationResult(
            tier=tier,
            complexity_score=round(combined, 4),
            heuristic_score=round(heuristic_score, 4),
            semantic_score=round(semantic_score, 4),
            signals=signals,
            reason=reason,
            prompt_vector=prompt_vector,
        )

    def _score_heuristics(self, request: ChatCompletionRequest) -> tuple[float, list[str]]:
        score = 0.42
        signals: list[str] = []

        non_system = [m for m in request.messages if m.role not in ("system", "developer")]
        combined_text = "\n".join(extract_text_content(m.content) for m in non_system)
        lower = combined_text.lower()
        token_count = count_messages_tokens(request.messages)

        if token_count < 45:
            score -= 0.10
            signals.append("short_prompt")
        elif token_count > 500:
            score += 0.32
            signals.append("very_long_prompt")
        elif token_count > 180:
            score += 0.18
            signals.append("long_prompt")

        if _CODE_PATTERN.search(combined_text):
            score += 0.28
            signals.append("code_block")

        if request.tools or request.tool_choice:
            score += 0.30
            signals.append("tool_calling")

        if isinstance(request.response_format, dict) and request.response_format.get("type") == "json_schema":
            score += 0.22
            signals.append("json_schema")

        if len(non_system) >= 4:
            score += 0.18
            signals.append(f"multi_turn:{len(non_system)}")

        complex_hits = [kw for kw in _COMPLEX_KEYWORDS if kw in lower]
        if complex_hits:
            score += min(0.38, 0.20 + 0.08 * (len(complex_hits) - 1))
            signals.append(f"complex_kw:{complex_hits[0]}")

        simple_hits = [kw for kw in _SIMPLE_KEYWORDS if kw in lower]
        if simple_hits and not complex_hits:
            score -= min(0.30, 0.22 + 0.04 * (len(simple_hits) - 1))
            signals.append(f"simple_kw:{simple_hits[0]}")

        return _clamp(score, 0.0, 1.0), signals


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))
