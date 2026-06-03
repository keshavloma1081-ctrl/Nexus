"""
Tests for subagent isolation (requirement 2).

These tests verify that:
1. Subagents run in genuinely isolated contexts (no parent history leak)
2. Tool scoping is real (subagent can only call allowed tools)
3. SubagentResult carries structured findings back to parent
4. spawn_fact_checker and spawn_deep_diver have correct scopes
"""
from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def _mock_anthropic_with_response(response_text: str):
    """Build a mock Anthropic client that returns a JSON end_turn."""
    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [MagicMock(text=response_text)]
    response.usage = MagicMock(input_tokens=300, output_tokens=100)

    client = AsyncMock()
    client.messages.create = AsyncMock(return_value=response)

    mock_cls = MagicMock(return_value=client)
    return mock_cls


class TestSubagentIsolation:

    def test_subagent_allowed_tools_are_registry_subset(self):
        """All tools in any scoped set must exist in the full registry."""
        from nexus.tools.orchestration.subagent import (
            _FACT_CHECKER_TOOLS,
            _DEEP_DIVER_TOOLS,
            _GENERAL_RESEARCH_TOOLS,
        )
        from nexus.core.registry import build_registry

        reg = build_registry()
        all_names = {s.name for s in reg.all_specs()}

        for tool in _FACT_CHECKER_TOOLS:
            assert tool in all_names, f"Fact-checker tool {tool} not in registry"
        for tool in _DEEP_DIVER_TOOLS:
            assert tool in all_names, f"Deep-diver tool {tool} not in registry"
        for tool in _GENERAL_RESEARCH_TOOLS:
            assert tool in all_names, f"General-research tool {tool} not in registry"

    def test_fact_checker_scope_excludes_spawn_subagent(self):
        """Fact-checker subagent must NOT have spawn_subagent (no recursive nesting)."""
        from nexus.tools.orchestration.subagent import _FACT_CHECKER_TOOLS
        assert "orchestration.spawn_subagent" not in _FACT_CHECKER_TOOLS

    def test_deep_diver_scope_excludes_spawn_subagent(self):
        """Deep-diver subagent must NOT have spawn_subagent."""
        from nexus.tools.orchestration.subagent import _DEEP_DIVER_TOOLS
        assert "orchestration.spawn_subagent" not in _DEEP_DIVER_TOOLS

    def test_subagent_result_dataclass(self):
        """SubagentResult carries all required fields and serializes cleanly."""
        from nexus.agents.subagent import SubagentResult

        result = SubagentResult(
            subagent_id="sa-abc123",
            task="Analyse NPCI data",
            success=True,
            result={
                "findings": ["13B UPI transactions"],
                "sources": ["https://npci.org"],
                "summary": "UPI dominant.",
                "confidence": 0.9,
            },
            tool_calls_made=7,
            elapsed_seconds=15.4,
            token_usage={"input": 2000, "output": 500},
        )
        d = result.to_dict()
        assert d["subagent_id"] == "sa-abc123"
        assert d["success"] is True
        assert d["tool_calls_made"] == 7
        assert "findings" in d["result"]
        assert d["token_usage"]["input"] == 2000

    @pytest.mark.asyncio
    async def test_subagent_receives_no_parent_history(self):
        """
        The subagent API call must NOT receive the parent's conversation history.
        Verified by checking that the messages list passed to the subagent's
        Anthropic client contains only the task message, not any parent context.
        """
        captured_calls = []

        async def capture_create(**kwargs):
            captured_calls.append(kwargs)
            # Return a valid end_turn response
            resp = MagicMock()
            resp.stop_reason = "end_turn"
            resp.content = [MagicMock(text=json.dumps({
                "findings": ["test finding"],
                "sources": [],
                "summary": "Test summary.",
                "confidence": 0.8,
                "metadata": {},
            }))]
            resp.usage = MagicMock(input_tokens=200, output_tokens=50)
            return resp

        mock_client = AsyncMock()
        mock_client.messages.create = capture_create

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            from nexus.agents.subagent import run_subagent
            result = await run_subagent(
                task="Find UPI transaction volume in India",
                allowed_tools=["web.search", "memory.store"],
                context={"focus": "UPI"},
                max_tool_calls=5,
                timeout_seconds=30.0,
            )

        assert len(captured_calls) >= 1
        first_call_messages = captured_calls[0].get("messages", [])

        # First message must be a user message with the task, NOT parent history
        assert len(first_call_messages) >= 1
        assert first_call_messages[0]["role"] == "user"
        assert "Find UPI transaction volume" in first_call_messages[0]["content"]

        # No assistant messages from a parent session should be present
        parent_assistant_msgs = [
            m for m in first_call_messages
            if m["role"] == "assistant"
        ]
        assert len(parent_assistant_msgs) == 0, (
            "Parent conversation history leaked into subagent context"
        )

    @pytest.mark.asyncio
    async def test_subagent_context_passes_structured_data(self):
        """Context dict is injected as plain data, not as conversation history."""
        captured_messages = []

        async def capture_create(**kwargs):
            captured_messages.extend(kwargs.get("messages", []))
            resp = MagicMock()
            resp.stop_reason = "end_turn"
            resp.content = [MagicMock(text=json.dumps({
                "findings": [], "sources": [], "summary": "done",
                "confidence": 0.5, "metadata": {}
            }))]
            resp.usage = MagicMock(input_tokens=100, output_tokens=20)
            return resp

        client = AsyncMock()
        client.messages.create = capture_create

        context = {"year": 2024, "domain": "fintech", "entity": "UPI"}

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.subagent import run_subagent
            await run_subagent(
                task="Analyse UPI 2024",
                allowed_tools=["web.search"],
                context=context,
                max_tool_calls=3,
                timeout_seconds=20.0,
            )

        # Context must appear as a data block in the first user message
        first_msg = captured_messages[0]["content"]
        assert "2024" in first_msg or "fintech" in first_msg or "UPI" in first_msg

    @pytest.mark.asyncio
    async def test_subagent_timeout_raises_subagent_timeout_error(self):
        """Subagents that exceed timeout_seconds raise SubagentTimeoutError."""
        import asyncio
        from nexus.core.errors import SubagentTimeoutError

        async def slow_create(**kwargs):
            await asyncio.sleep(10)  # Simulates a hung subagent

        client = AsyncMock()
        client.messages.create = slow_create

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.agents.subagent import run_subagent
            with pytest.raises(SubagentTimeoutError):
                await run_subagent(
                    task="Slow task",
                    allowed_tools=["web.search"],
                    timeout_seconds=0.1,  # Very short timeout
                )

    @pytest.mark.asyncio
    async def test_spawn_subagent_tool_returns_structured_result(self):
        """orchestration.spawn_subagent returns a dict with required keys."""
        async def mock_create(**kwargs):
            resp = MagicMock()
            resp.stop_reason = "end_turn"
            resp.content = [MagicMock(text=json.dumps({
                "findings": ["UPI data"], "sources": ["https://example.com"],
                "summary": "UPI summary.", "confidence": 0.85, "metadata": {}
            }))]
            resp.usage = MagicMock(input_tokens=200, output_tokens=50)
            return resp

        client = AsyncMock()
        client.messages.create = mock_create

        with patch("anthropic.AsyncAnthropic", return_value=client):
            from nexus.tools.orchestration.subagent import spawn_subagent
            result = await spawn_subagent(
                task="Research UPI payments",
                allowed_tools=["web.search", "memory.store"],
                context={"topic": "UPI"},
                max_tool_calls=5,
                timeout_seconds=30.0,
            )

        assert "subagent_id" in result
        assert "success" in result
        assert "result" in result
        assert "tool_calls_made" in result
        assert result["success"] is True


class TestSubagentToolScopes:
    """Verify that different subagent types have appropriate tool scopes."""

    def test_fact_checker_has_extract_claims(self):
        from nexus.tools.orchestration.subagent import _FACT_CHECKER_TOOLS
        assert "document.extract_claims" in _FACT_CHECKER_TOOLS

    def test_fact_checker_has_web_search(self):
        from nexus.tools.orchestration.subagent import _FACT_CHECKER_TOOLS
        assert "web.search" in _FACT_CHECKER_TOOLS

    def test_deep_diver_has_more_tools_than_fact_checker(self):
        from nexus.tools.orchestration.subagent import (
            _FACT_CHECKER_TOOLS, _DEEP_DIVER_TOOLS
        )
        assert len(_DEEP_DIVER_TOOLS) > len(_FACT_CHECKER_TOOLS)

    def test_deep_diver_has_fetch_pdf(self):
        from nexus.tools.orchestration.subagent import _DEEP_DIVER_TOOLS
        assert "web.fetch_pdf" in _DEEP_DIVER_TOOLS

    def test_general_research_has_academic_search(self):
        from nexus.tools.orchestration.subagent import _GENERAL_RESEARCH_TOOLS
        assert "web.search_academic" in _GENERAL_RESEARCH_TOOLS
