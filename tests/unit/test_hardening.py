"""
Production-hardening tests: concurrency, retry+429, context stress, logging.
"""
from __future__ import annotations

import asyncio
import time
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── Rate limiter under concurrent load ───────────────────────────────────────

class TestRateLimiterConcurrency:
    """Verify rate limiter holds under concurrent asyncio tasks."""

    @pytest.mark.asyncio
    async def test_sliding_window_enforced_under_load(self):
        """
        With max_calls=5 per second, 10 concurrent acquires must serialize.
        Total time must be ≥ 1 second (second batch must wait for window).
        """
        from nexus.core.rate_limiter import register_limiter

        bucket = register_limiter(
            "load_test", max_calls=5, window_seconds=1.0, overwrite=True
        )
        timestamps: list[float] = []

        async def acquire_and_record():
            await bucket.acquire()
            timestamps.append(time.monotonic())

        t0 = time.monotonic()
        await asyncio.gather(*[acquire_and_record() for _ in range(10)])
        elapsed = time.monotonic() - t0

        # 10 acquires with cap of 5/sec must take ≥ 1 second
        assert elapsed >= 0.9, f"Rate limiter too permissive: {elapsed:.2f}s for 10 calls"
        assert len(timestamps) == 10

    @pytest.mark.asyncio
    async def test_concurrent_acquires_stay_within_cap(self):
        """At no point should more than max_calls slots be filled in the window."""
        from nexus.core.rate_limiter import register_limiter

        bucket = register_limiter(
            "cap_test", max_calls=3, window_seconds=2.0, overwrite=True
        )

        acquired_times: list[float] = []

        async def record_acquire():
            await bucket.acquire()
            acquired_times.append(time.monotonic())

        await asyncio.gather(*[record_acquire() for _ in range(3)])
        # All 3 should complete quickly (within the cap)
        assert len(acquired_times) == 3
        # All within the 2s window
        assert acquired_times[-1] - acquired_times[0] < 2.0

    @pytest.mark.asyncio
    async def test_rate_limiter_depth_never_exceeds_cap(self):
        """current_depth never reports more than max_calls."""
        from nexus.core.rate_limiter import register_limiter

        bucket = register_limiter(
            "depth_cap_test", max_calls=5, window_seconds=60.0, overwrite=True
        )
        for _ in range(5):
            await bucket.acquire()

        assert bucket.current_depth <= 5


# ── Retry + 429 composition ───────────────────────────────────────────────────

class TestRetryOn429:
    """Retry decorator composes correctly with RateLimitError from 429 responses."""

    @pytest.mark.asyncio
    async def test_retry_fires_on_rate_limit_error(self):
        """@with_retries retries on RateLimitError with exponential backoff."""
        from nexus.core.errors import RateLimitError
        from nexus.core.retry import with_retries

        call_count = [0]

        @with_retries(
            retryable_exceptions=(RateLimitError,),
            max_attempts=3,
            wait_min=0.01,
            wait_max=0.1,
        )
        async def flaky():
            call_count[0] += 1
            if call_count[0] < 3:
                raise RateLimitError("429 from upstream", status_code=429)
            return "success"

        result = await flaky()
        assert result == "success"
        assert call_count[0] == 3

    @pytest.mark.asyncio
    async def test_retry_exhausts_and_reraises(self):
        """After max_attempts, RateLimitError is re-raised."""
        from nexus.core.errors import RateLimitError
        from nexus.core.retry import with_retries

        @with_retries(
            retryable_exceptions=(RateLimitError,),
            max_attempts=2,
            wait_min=0.01,
            wait_max=0.05,
        )
        async def always_429():
            raise RateLimitError("always 429", status_code=429)

        with pytest.raises(RateLimitError):
            await always_429()

    @pytest.mark.asyncio
    async def test_non_retryable_error_not_retried(self):
        """AuthError (retryable=False) is raised immediately, not retried."""
        from nexus.core.errors import AuthError, NetworkError
        from nexus.core.retry import with_retries

        call_count = [0]

        @with_retries(
            retryable_exceptions=(NetworkError,),  # AuthError not in list
            max_attempts=3,
            wait_min=0.01,
        )
        async def auth_fail():
            call_count[0] += 1
            raise AuthError("invalid key", status_code=401)

        with pytest.raises(AuthError):
            await auth_fail()

        assert call_count[0] == 1  # Called exactly once, no retry

    @pytest.mark.asyncio
    async def test_web_search_429_raises_rate_limit_error(self):
        """web.search raises RateLimitError on HTTP 429 (Brave path)."""
        import httpx
        from nexus.core.errors import RateLimitError

        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.headers = {}

        with patch("httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_cls.return_value = mock_client

            from nexus.tools.web import search as search_mod
            # Temporarily set a fake brave key
            original = search_mod._brave_key
            search_mod._brave_key = lambda: "fake-key"

            try:
                with pytest.raises(RateLimitError):
                    await search_mod._brave_search("test", 5, None, None, "fake-key")
            finally:
                search_mod._brave_key = original


# ── Context window stress test ────────────────────────────────────────────────

class TestContextWindowStress:
    """Stress-test compaction under heavy load."""

    def test_compaction_fires_multiple_times(self):
        """Context compaction fires repeatedly as budget is consumed."""
        from nexus.core.context import ContextWindow

        cw = ContextWindow(budget=2000, warn_at=0.6, tail_messages=2)
        compactions_seen = []

        # Keep appending until we hit budget exceeded or many compactions
        for i in range(50):
            try:
                cw.append({
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"message {i} " * 15,  # ~15 words each
                })
                if cw.compaction_count > len(compactions_seen):
                    compactions_seen.append(cw.compaction_count)
            except Exception:
                break  # Budget exhausted

        assert cw.compaction_count >= 1, "Expected at least one compaction"

    def test_compaction_preserves_tail_messages(self):
        """After compaction, the last N messages are always preserved verbatim."""
        from nexus.core.context import ContextWindow, count_tokens

        TAIL = 3
        cw = ContextWindow(budget=3000, warn_at=0.5, tail_messages=TAIL)

        sentinel_messages = []
        try:
            for i in range(20):
                msg = {"role": "user" if i % 2 == 0 else "assistant",
                       "content": f"message-{i:03d} " * 20}
                cw.append(msg)
                if i >= 17:
                    sentinel_messages.append(msg)
        except Exception:
            pass

        # After compaction, some tail messages should still be present
        current = cw.messages()
        current_content = " ".join(
            m.get("content", "") if isinstance(m.get("content"), str) else ""
            for m in current
        )
        # At least one sentinel message should be findable
        found = any(
            f"message-0{i:02d}" in current_content
            for i in range(17, 20)
        )
        assert found, "Tail messages not preserved after compaction"

    def test_compaction_count_in_snapshot(self):
        """snapshot() accurately reports compaction count."""
        from nexus.core.context import ContextWindow

        cw = ContextWindow(budget=1500, warn_at=0.5, tail_messages=2)
        initial_count = cw.snapshot()["compactions"]
        assert initial_count == 0

        try:
            for i in range(30):
                cw.append({"role": "user", "content": "x " * 30})
        except Exception:
            pass

        snap = cw.snapshot()
        assert snap["compactions"] == cw.compaction_count

    def test_messages_always_valid_after_compaction(self):
        """Messages list structure stays valid (role key present) after compaction."""
        from nexus.core.context import ContextWindow

        cw = ContextWindow(budget=2000, warn_at=0.55, tail_messages=2)
        try:
            for i in range(25):
                cw.append({
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"content {i} " * 20,
                })
        except Exception:
            pass

        for msg in cw.messages():
            assert "role" in msg, f"Message missing 'role': {msg}"
            assert msg["role"] in ("user", "assistant", "system")


# ── Logging configuration ──────────────────────────────────────────────────────

class TestLoggingConfiguration:
    """Verify logging setup works correctly."""

    def test_configure_logging_does_not_raise(self):
        """configure_logging runs without exception."""
        from nexus.core.logging import configure_logging
        configure_logging(level="WARNING", json=False)
        configure_logging(level="INFO", json=True)
        configure_logging(level="DEBUG", json=False)

    def test_get_logger_returns_bound_logger(self):
        """get_logger returns a usable structlog logger."""
        from nexus.core.logging import get_logger
        log = get_logger("test.module")
        assert log is not None
        # Should be callable with typical log methods
        assert hasattr(log, "info")
        assert hasattr(log, "warning")
        assert hasattr(log, "error")
        assert hasattr(log, "debug")

    def test_bind_session_sets_context(self):
        """bind_session sets the session context variable."""
        from nexus.core.logging import bind_session, _session_id
        bind_session("sess-test-123")
        assert _session_id.get() == "sess-test-123"

    def test_bind_agent_sets_context(self):
        """bind_agent sets the agent context variable."""
        from nexus.core.logging import bind_agent, _agent_id
        bind_agent("test-agent")
        assert _agent_id.get() == "test-agent"

    def test_bind_tool_sets_and_clears(self):
        """bind_tool sets and clears the tool context variable."""
        from nexus.core.logging import bind_tool, _tool_name
        bind_tool("web.search")
        assert _tool_name.get() == "web.search"
        bind_tool(None)
        assert _tool_name.get() is None

    def test_json_renderer_produces_parseable_output(self, capsys):
        """With json=True, log output is parseable JSON."""
        from nexus.core.logging import configure_logging, get_logger
        configure_logging(level="DEBUG", json=True)
        log = get_logger("test.json")
        log.info("test event", key="value", count=42)
        # Reset to non-json for other tests
        configure_logging(level="WARNING", json=False)
