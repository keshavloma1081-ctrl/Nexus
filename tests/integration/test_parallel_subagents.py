"""Tests for parallel subagent execution."""
from __future__ import annotations

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def _make_subagent_resp(findings: list[str]) -> MagicMock:
    resp = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content = [MagicMock(text=json.dumps({
        "findings": findings,
        "sources": ["https://example.com"],
        "summary": f"Found {len(findings)} findings.",
        "confidence": 0.8,
        "metadata": {},
    }))]
    resp.usage = MagicMock(input_tokens=200, output_tokens=50)
    return resp


class TestParallelSubagents:

    @pytest.mark.asyncio
    async def test_runs_multiple_tasks_concurrently(self):
        """spawn_parallel_subagents runs all tasks and returns aggregated results."""
        completion_order = []

        async def mock_create(**kwargs):
            # Each subagent responds slightly differently
            msgs = kwargs.get("messages", [])
            task_text = msgs[0]["content"] if msgs else ""
            idx = hash(task_text) % 3
            finding = f"Finding from subagent {idx}"
            completion_order.append(idx)
            return _make_subagent_resp([finding])

        client = AsyncMock()
        client.messages.create = mock_create

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.parallel import spawn_parallel_subagents

            tasks = [
                {"task": f"Research sub-question {i}", "allowed_tools": ["web.search"], "max_tool_calls": 3}
                for i in range(4)
            ]
            result = await spawn_parallel_subagents(tasks, max_concurrent=4)

        assert result.task_count == 4
        assert result.succeeded >= 1  # At least some succeeded
        assert result.elapsed_seconds > 0

    @pytest.mark.asyncio
    async def test_semaphore_limits_concurrency(self):
        """max_concurrent=2 means at most 2 subagents run at the same time."""
        concurrent_count = [0]
        max_seen = [0]

        async def mock_create(**kwargs):
            concurrent_count[0] += 1
            max_seen[0] = max(max_seen[0], concurrent_count[0])
            await asyncio.sleep(0.05)  # Brief pause to expose concurrency
            concurrent_count[0] -= 1
            return _make_subagent_resp(["finding"])

        client = AsyncMock()
        client.messages.create = mock_create

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.parallel import spawn_parallel_subagents

            tasks = [
                {"task": f"Task {i}", "allowed_tools": ["web.search"], "max_tool_calls": 2}
                for i in range(6)
            ]
            await spawn_parallel_subagents(tasks, max_concurrent=2)

        # With semaphore limiting to 2, max concurrent should never exceed 2
        assert max_seen[0] <= 2, f"Concurrency exceeded limit: {max_seen[0]}"

    @pytest.mark.asyncio
    async def test_failed_subagent_does_not_abort_others(self):
        """If one subagent fails, the rest complete normally."""
        call_count = [0]

        async def mock_create(**kwargs):
            call_count[0] += 1
            n = call_count[0]
            if n == 2:
                raise RuntimeError("Simulated subagent failure")
            return _make_subagent_resp([f"Finding {n}"])

        client = AsyncMock()
        client.messages.create = mock_create

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.parallel import spawn_parallel_subagents

            tasks = [
                {"task": f"Task {i}", "allowed_tools": ["web.search"], "max_tool_calls": 2}
                for i in range(3)
            ]
            result = await spawn_parallel_subagents(tasks, max_concurrent=3)

        # 1 failed, 2 succeeded (or at least 1)
        assert result.failed >= 1
        assert result.succeeded >= 1
        assert result.task_count == 3

    @pytest.mark.asyncio
    async def test_merged_findings_deduplicates(self):
        """Duplicate findings across subagents are removed."""
        async def mock_create(**kwargs):
            return _make_subagent_resp(["UPI 13B transactions", "PhonePe 47%"])

        client = AsyncMock()
        client.messages.create = mock_create

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.parallel import spawn_parallel_subagents

            tasks = [
                {"task": f"Task {i}", "allowed_tools": ["web.search"], "max_tool_calls": 2}
                for i in range(3)
            ]
            result = await spawn_parallel_subagents(tasks, max_concurrent=3)

        d = result.to_dict()
        # "UPI 13B transactions" and "PhonePe 47%" should each appear once
        assert len([f for f in d["merged_findings"] if "UPI 13B" in f]) <= 1

    @pytest.mark.asyncio
    async def test_spawn_parallel_research_tool_handler(self):
        """spawn_parallel_research returns a structured dict."""
        async def mock_create(**kwargs):
            return _make_subagent_resp(["Market share data", "Volume data"])

        client = AsyncMock()
        client.messages.create = mock_create

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.parallel import spawn_parallel_research

            result = await spawn_parallel_research(
                sub_questions=["What is UPI volume?", "Who leads market share?"],
                max_concurrent=2,
            )

        assert "task_count" in result
        assert result["task_count"] == 2
        assert "merged_findings" in result
        assert "elapsed_seconds" in result


class TestParallelVsSequential:

    @pytest.mark.asyncio
    async def test_parallel_faster_than_sequential_wall_clock(self):
        """
        Parallel execution of 4 tasks should complete faster than sequential
        when each task takes meaningful time (simulated with sleep).
        """
        TASK_DURATION = 0.1  # 100ms per task

        async def slow_create(**kwargs):
            await asyncio.sleep(TASK_DURATION)
            return _make_subagent_resp(["slow finding"])

        client = AsyncMock()
        client.messages.create = slow_create

        tasks = [
            {"task": f"Task {i}", "allowed_tools": ["web.search"], "max_tool_calls": 2}
            for i in range(4)
        ]

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.parallel import spawn_parallel_subagents
            import time

            t0 = time.monotonic()
            await spawn_parallel_subagents(tasks, max_concurrent=4)
            parallel_time = time.monotonic() - t0

        # With max_concurrent=4 and 4 tasks of 0.1s each, should finish in ~0.1s
        # Sequential would take ~0.4s. Allow 3x buffer for overhead.
        sequential_estimate = len(tasks) * TASK_DURATION
        assert parallel_time < sequential_estimate * 0.8, (
            f"Parallel ({parallel_time:.2f}s) not faster than ~sequential ({sequential_estimate:.2f}s)"
        )
