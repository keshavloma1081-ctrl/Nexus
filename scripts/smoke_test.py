"""
NEXUS smoke test: validates the full stack end-to-end without real API calls.

Mocks the Anthropic client at the module level so all tool handlers
that call the LLM also receive proper stub responses.
"""
from __future__ import annotations

import asyncio
import json
import sys
import pathlib
import time
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


def _text_block(text: str) -> MagicMock:
    b = MagicMock()
    b.type = "text"
    b.text = text
    return b


def _tool_block(tid: str, name: str, inp: dict) -> MagicMock:
    b = MagicMock()
    b.type = "tool_use"
    b.id = tid
    b.name = name
    b.input = inp
    return b


def _resp(stop: str, blocks: list) -> MagicMock:
    r = MagicMock()
    r.stop_reason = stop
    r.content = blocks
    r.usage = MagicMock(input_tokens=500, output_tokens=100)
    return r


# Orchestrator-level mock responses
ORCH_RESPONSES = [
    _resp("tool_use", [_tool_block("t1", "orchestration.decompose_question",
        {"research_question": "What is the state of UPI payments in India?", "depth": "medium"})]),
    _resp("tool_use", [_tool_block("t2", "web.search",
        {"query": "UPI payments India 2024", "max_results": 5})]),
    _resp("tool_use", [_tool_block("t3", "memory.store",
        {"content": "UPI processed 13.1B transactions in Oct 2024",
         "memory_type": "finding", "tags": ["UPI"], "source_url": "https://example.com", "confidence": 0.9})]),
    _resp("tool_use", [_tool_block("t4", "analysis.synthesise",
        {"findings": ["UPI processed 13.1B transactions in Oct 2024"],
         "research_question": "What is the state of UPI payments in India?"})]),
    _resp("tool_use", [_tool_block("t5", "export.write_report",
        {"title": "UPI 2024", "synthesis": "UPI dominant payment rail in India.",
         "research_question": "What is the state of UPI payments in India?"})]),
    _resp("end_turn", [_text_block(
        "Research complete. UPI processed 13.1 billion transactions in October 2024. "
        "Full report written to artifacts/.")]),
]

# Tool-level LLM stub (returned by all internal anthropic calls)
TOOL_LLM_STUB = MagicMock()
TOOL_LLM_STUB.content = [MagicMock(
    text='{"sub_questions": [{"question": "Q1", "priority": 1, "reasoning": "r"}], "research_plan": "plan", "synthesis": "UPI is dominant", "confidence_level": "high", "evidence_gaps": []}'
)]


async def run_smoke_test() -> bool:
    print("=" * 60)
    print("NEXUS Smoke Test")
    print("=" * 60)

    from nexus.core.logging import configure_logging
    configure_logging(level="WARNING")

    print("\n[1/5] Validating tool registry...", end=" ")
    from nexus.core.registry import build_registry
    reg = build_registry()
    assert len(reg) >= 50
    assert len(reg.by_namespace()) >= 4
    print(f"OK ({len(reg)} tools, {len(reg.by_namespace())} namespaces)")

    print("[2/5] Validating error hierarchy...", end=" ")
    from nexus.core.errors import NetworkError, AuthError
    assert NetworkError("x", status_code=429).retryable is True
    assert AuthError("x").retryable is False
    print("OK")

    print("[3/5] Validating rate limiter...", end=" ")
    from nexus.core.rate_limiter import register_limiter, all_utilisation
    register_limiter("smoke_test", max_calls=5, window_seconds=1.0, overwrite=True)
    util = all_utilisation()
    assert "smoke_test" in util
    print("OK")

    print("[4/5] Validating memory store...", end=" ")
    from nexus.tools.memory.store import reset_store
    store = reset_store()
    store.store("test finding", memory_type="finding", tags=["test"])
    results = store.retrieve("test finding")
    assert len(results) == 1
    print("OK")

    print("[5/5] Running mock orchestrator session...", end=" ")

    orch_iter = iter(ORCH_RESPONSES)

    async def mock_orch_create(**kwargs):
        try:
            return next(orch_iter)
        except StopIteration:
            return _resp("end_turn", [_text_block("Done.")])

    # Tool LLM stub — for all internal anthropic calls in tool handlers
    async def mock_tool_create(**kwargs):
        return TOOL_LLM_STUB

    reset_store()

    mock_client_orch = AsyncMock()
    mock_client_orch.messages.create = mock_orch_create

    mock_client_tool = AsyncMock()
    mock_client_tool.messages.create = mock_tool_create

    call_count = 0
    def mock_anthropic_cls(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # First call = orchestrator, rest = tool handlers
        if call_count == 1:
            return mock_client_orch
        return mock_client_tool

    with patch("anthropic.AsyncAnthropic", side_effect=mock_anthropic_cls):
        from nexus.agents.orchestrator import Orchestrator
        orch = Orchestrator()
        result = await orch.run(
            "What is the state of UPI payments in India?",
            max_tool_calls=20,
            token_budget=50_000,
        )

    assert result.tool_call_count >= 5, f"Expected ≥5 tool calls, got {result.tool_call_count}"
    assert result.trace_path is not None
    assert pathlib.Path(result.trace_path).exists()
    print(f"OK ({result.tool_call_count} tool calls, trace: {result.trace_path})")

    # Validate trace
    from nexus.core.tracer import load_trace, summarise_trace
    events = load_trace(result.trace_path)
    assert len(events) > 0
    event_types = {e["event_type"] for e in events}
    assert "session_start" in event_types
    assert "tool_call" in event_types
    assert "session_end" in event_types
    summary = summarise_trace(result.trace_path)
    print(f"\n  Trace: {summary['total_tool_calls']} tool calls, {summary['total_events']} events")

    report_artifacts = [p for p in result.artifact_paths if ".md" in p]
    if report_artifacts:
        print(f"  Report: {report_artifacts[0]}")

    print("\n" + "=" * 60)
    print("ALL SMOKE TESTS PASSED ✓")
    print("=" * 60)
    return True


if __name__ == "__main__":
    import os
    os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-stub")
    success = asyncio.run(run_smoke_test())
    sys.exit(0 if success else 1)
