"""Async SQLite accounting ledger for non-blocking per-request cost & latency persistence."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterable
from pathlib import Path

import aiosqlite
import structlog

from app.schemas import LedgerEntry, StatsResponse

logger = structlog.get_logger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS request_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    route_tier TEXT NOT NULL,
    model_used TEXT NOT NULL,
    provider TEXT NOT NULL,
    cache_status TEXT NOT NULL,
    cache_similarity REAL,
    routing_score REAL NOT NULL,
    routing_reason TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    saved_cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    fallback_triggered INTEGER NOT NULL,
    fallback_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_ledger_timestamp ON request_ledger(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_ledger_tier ON request_ledger(route_tier);
"""


class AccountingLedger:
    """Async SQLite ledger with a non-blocking background writer queue."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._queue: asyncio.Queue[LedgerEntry] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._initialized = False

    async def initialize(self) -> None:
        """Open SQLite connection, create schema, and start background writer."""
        if self._initialized:
            return
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.executescript(CREATE_TABLE_SQL)
        await self._conn.commit()
        self._worker_task = asyncio.create_task(self._writer_loop(), name="ledger-writer")
        self._initialized = True
        logger.info("accounting_ledger_initialized", db_path=self.db_path)

    async def close(self) -> None:
        """Flush pending writes and close SQLite connection."""
        if not self._initialized:
            return
        await self.flush()
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        self._initialized = False

    def is_connected(self) -> bool:
        """Return whether the SQLite connection is active."""
        return self._initialized and self._conn is not None

    def record_async(self, entry: LedgerEntry) -> None:
        """Schedule a ledger entry for asynchronous background persistence."""
        if not self._initialized:
            return
        self._queue.put_nowait(entry)

    async def record(self, entry: LedgerEntry) -> None:
        """Directly persist a ledger entry (useful in standalone scripts/tests)."""
        if not self._initialized:
            await self.initialize()
        await self._insert_entry(entry)

    async def flush(self) -> None:
        """Wait until all queued ledger entries are committed to SQLite."""
        if not self._initialized:
            return
        await self._queue.join()

    async def _writer_loop(self) -> None:
        while True:
            entry = await self._queue.get()
            try:
                await self._insert_entry(entry)
            except Exception as exc:
                logger.error("ledger_write_failed", error=str(exc), request_id=entry.request_id)
            finally:
                self._queue.task_done()

    async def _insert_entry(self, entry: LedgerEntry) -> None:
        assert self._conn is not None
        await self._conn.execute(
            """
            INSERT INTO request_ledger (
                request_id, trace_id, timestamp, route_tier, model_used, provider,
                cache_status, cache_similarity, routing_score, routing_reason,
                prompt_tokens, completion_tokens, total_tokens,
                cost_usd, saved_cost_usd, latency_ms,
                fallback_triggered, fallback_count, status, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.request_id,
                entry.trace_id,
                entry.timestamp,
                entry.route_tier,
                entry.model_used,
                entry.provider,
                entry.cache_status,
                entry.cache_similarity,
                entry.routing_score,
                entry.routing_reason,
                entry.prompt_tokens,
                entry.completion_tokens,
                entry.total_tokens,
                entry.cost_usd,
                entry.saved_cost_usd,
                entry.latency_ms,
                1 if entry.fallback_triggered else 0,
                entry.fallback_count,
                entry.status,
                entry.error_message,
            ),
        )
        await self._conn.commit()

    async def get_recent_entries(self, limit: int = 100) -> list[LedgerEntry]:
        """Fetch most recent ledger entries ordered newest-first."""
        if not self._initialized or self._conn is None:
            return []
        cursor = await self._conn.execute(
            "SELECT * FROM request_ledger ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            LedgerEntry(
                id=row["id"],
                request_id=row["request_id"],
                trace_id=row["trace_id"],
                timestamp=row["timestamp"],
                route_tier=row["route_tier"],
                model_used=row["model_used"],
                provider=row["provider"],
                cache_status=row["cache_status"],
                cache_similarity=row["cache_similarity"],
                routing_score=row["routing_score"],
                routing_reason=row["routing_reason"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
                cost_usd=row["cost_usd"],
                saved_cost_usd=row["saved_cost_usd"],
                latency_ms=row["latency_ms"],
                fallback_triggered=bool(row["fallback_triggered"]),
                fallback_count=row["fallback_count"],
                status=row["status"],
                error_message=row["error_message"],
            )
            for row in rows
        ]

    async def get_stats(self) -> StatsResponse:
        """Compute aggregated KPIs from the ledger."""
        if not self._initialized or self._conn is None:
            return StatsResponse(
                total_requests=0,
                successful_requests=0,
                failed_requests=0,
                cache_hits=0,
                cache_misses=0,
                cache_bypasses=0,
                cache_hit_rate=0.0,
                fast_tier_requests=0,
                frontier_tier_requests=0,
                fallback_requests=0,
                total_cost_usd=0.0,
                total_saved_cost_usd=0.0,
                avg_latency_ms=0.0,
                p95_latency_ms=0.0,
            )

        cursor = await self._conn.execute(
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
        )
        row = await cursor.fetchone()
        total = int(row["total_requests"] or 0)
        cache_hits = int(row["cache_hits"] or 0)
        cache_misses = int(row["cache_misses"] or 0)
        cache_eligible = cache_hits + cache_misses
        hit_rate = (cache_hits / cache_eligible) if cache_eligible > 0 else 0.0

        lat_cursor = await self._conn.execute(
            "SELECT latency_ms FROM request_ledger ORDER BY latency_ms ASC"
        )
        lat_rows = await lat_cursor.fetchall()
        p95 = _percentile([float(r["latency_ms"]) for r in lat_rows], 95.0)

        return StatsResponse(
            total_requests=total,
            successful_requests=int(row["successful_requests"] or 0),
            failed_requests=int(row["failed_requests"] or 0),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            cache_bypasses=int(row["cache_bypasses"] or 0),
            cache_hit_rate=round(hit_rate, 4),
            fast_tier_requests=int(row["fast_tier_requests"] or 0),
            frontier_tier_requests=int(row["frontier_tier_requests"] or 0),
            fallback_requests=int(row["fallback_requests"] or 0),
            total_cost_usd=round(float(row["total_cost_usd"] or 0.0), 8),
            total_saved_cost_usd=round(float(row["total_saved_cost_usd"] or 0.0), 8),
            avg_latency_ms=round(float(row["avg_latency_ms"] or 0.0), 2),
            p95_latency_ms=round(p95, 2),
        )


def _percentile(sorted_values: Iterable[float], pct: float) -> float:
    values = list(sorted_values)
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (pct / 100.0) * (len(values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    frac = rank - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac
