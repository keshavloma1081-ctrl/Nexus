"""
Shared pytest fixtures for NEXUS test suite.

Fixtures here are available to all tests without explicit import.
"""
from __future__ import annotations

import os
import pathlib
import pytest

from nexus.tools.memory.store import reset_store


# ── Environment ───────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def stub_api_key(monkeypatch):
    """Ensure ANTHROPIC_API_KEY is always set, even if not in environment."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-stub")


@pytest.fixture(autouse=True)
def fresh_memory_store():
    """Reset the global memory store before each test."""
    reset_store()
    yield
    reset_store()


@pytest.fixture(autouse=True)
def fresh_registry():
    """Reset the registry singleton so tests don't share state."""
    import nexus.core.registry as _r
    original = _r._REGISTRY
    _r._REGISTRY = None
    yield
    _r._REGISTRY = original


# ── Artifact isolation ────────────────────────────────────────────────────────

@pytest.fixture
def artifact_dir(tmp_path, monkeypatch):
    """Redirect artifact writes to tmp_path during tests."""
    import nexus.tools.export.writer as writer
    original = writer._artifact_dir
    writer._artifact_dir = lambda: tmp_path
    yield tmp_path
    writer._artifact_dir = original


# ── Tracer ────────────────────────────────────────────────────────────────────

@pytest.fixture
def tracer(tmp_path):
    """Provide a SessionTracer that writes to tmp_path."""
    from nexus.core.tracer import SessionTracer
    t = SessionTracer(session_id="test-session", output_dir=str(tmp_path))
    yield t
    try:
        t.close()
    except Exception:
        pass


# ── Mock Anthropic client ─────────────────────────────────────────────────────

@pytest.fixture
def mock_anthropic_end_turn():
    """
    Patch anthropic.AsyncAnthropic globally with a client that always
    returns an end_turn response with a canned JSON payload.
    """
    from unittest.mock import AsyncMock, MagicMock, patch
    import json

    canned = json.dumps({
        "findings": ["Test finding"],
        "sources": ["https://example.com"],
        "summary": "Test summary.",
        "confidence": 0.8,
        "metadata": {},
        "sub_questions": [{"question": "Q", "priority": 1, "reasoning": "r"}],
        "research_plan": "plan",
        "synthesis": "Synthesis text.",
        "confidence_level": "high",
        "evidence_gaps": [],
    })

    resp = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content = [MagicMock(text=canned)]
    resp.usage = MagicMock(input_tokens=100, output_tokens=50)

    client = AsyncMock()
    client.messages.create = AsyncMock(return_value=resp)

    with patch("anthropic.AsyncAnthropic", return_value=client) as mock_cls:
        yield mock_cls, client, resp
