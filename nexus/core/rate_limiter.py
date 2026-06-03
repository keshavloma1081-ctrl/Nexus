"""
Token-bucket rate limiter with async support.

Each named limiter has its own bucket. All limiters are registered in
a global registry so the orchestrator can inspect current utilisation.

Redis-backed variant can be swapped in by changing the backend; the
interface stays identical so call-sites do not change.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator

from nexus.core.logging import get_logger

log = get_logger(__name__)


@dataclass
class _Bucket:
    """Sliding-window counter: tracks call timestamps within the window."""

    name: str
    max_calls: int
    window_seconds: float
    _timestamps: deque[float] = field(default_factory=deque, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def acquire(self) -> float:
        """
        Wait until a slot is available, then record the call.
        Returns the wait duration (seconds) for observability.
        """
        async with self._lock:
            waited = 0.0
            while True:
                now = time.monotonic()
                # Evict timestamps outside the window
                cutoff = now - self.window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                if len(self._timestamps) < self.max_calls:
                    self._timestamps.append(now)
                    if waited:
                        log.debug(
                            "rate_limiter.slot_acquired",
                            limiter=self.name,
                            waited_s=round(waited, 3),
                        )
                    return waited

                # Must wait until the oldest call exits the window
                sleep_for = self.window_seconds - (now - self._timestamps[0]) + 0.01
                log.debug(
                    "rate_limiter.throttling",
                    limiter=self.name,
                    sleep_s=round(sleep_for, 3),
                    queue_depth=len(self._timestamps),
                )
                await asyncio.sleep(sleep_for)
                waited += sleep_for

    @property
    def current_depth(self) -> int:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        return sum(1 for ts in self._timestamps if ts > cutoff)


# ── Global registry ───────────────────────────────────────────────────────────

_registry: dict[str, _Bucket] = {}


def register_limiter(
    name: str,
    max_calls: int,
    window_seconds: float = 60.0,
    *,
    overwrite: bool = False,
) -> _Bucket:
    """Create and register a named bucket. Safe to call multiple times."""
    if name in _registry and not overwrite:
        return _registry[name]
    bucket = _Bucket(name=name, max_calls=max_calls, window_seconds=window_seconds)
    _registry[name] = bucket
    log.info(
        "rate_limiter.registered",
        name=name,
        max_calls=max_calls,
        window_s=window_seconds,
    )
    return bucket


def get_limiter(name: str) -> _Bucket:
    if name not in _registry:
        raise KeyError(f"No rate limiter registered with name {name!r}")
    return _registry[name]


def all_utilisation() -> dict[str, dict]:
    """Return current depth + capacity for every registered bucket."""
    return {
        name: {
            "depth": b.current_depth,
            "capacity": b.max_calls,
            "window_s": b.window_seconds,
        }
        for name, b in _registry.items()
    }


@asynccontextmanager
async def rate_limited(name: str) -> AsyncIterator[None]:
    """Context manager: acquire a slot then yield."""
    bucket = get_limiter(name)
    await bucket.acquire()
    yield


# ── Bootstrap default limiters (called by app startup) ───────────────────────

def bootstrap_limiters(
    anthropic_rpm: int = 50,
    search_rpm: int = 20,
    scrape_rps: float = 2.0,
) -> None:
    register_limiter("anthropic", anthropic_rpm, window_seconds=60.0)
    register_limiter("search", search_rpm, window_seconds=60.0)
    register_limiter("scrape", int(scrape_rps * 10), window_seconds=10.0)
    log.info("rate_limiter.bootstrap_complete")
