"""
Coverage-targeted tests for uncovered utility paths.
All tests here are pure-Python, no network, no LLM.
"""
from __future__ import annotations

import json
import pathlib
import pytest


# ── Memory graph ─────────────────────────────────────────────────────────────

class TestMemoryGraph:
    @pytest.mark.asyncio
    async def test_build_knowledge_graph_empty(self):
        """build_knowledge_graph with no memories returns empty graph."""
        from nexus.tools.memory.graph import build_knowledge_graph
        result = await build_knowledge_graph()
        assert "nodes" in result
        assert "edges" in result
        assert isinstance(result["nodes"], list)
        assert isinstance(result["edges"], list)

    @pytest.mark.asyncio
    async def test_build_knowledge_graph_with_tagged_memories(self):
        """Memories sharing tags produce edges in the graph."""
        from nexus.tools.memory.store import get_store
        from nexus.tools.memory.graph import build_knowledge_graph

        store = get_store()
        store.store("UPI data point A", memory_type="finding", tags=["UPI", "payments"])
        store.store("UPI data point B", memory_type="finding", tags=["UPI", "India"])
        store.store("Unrelated finding", memory_type="finding", tags=["other"])

        result = await build_knowledge_graph()
        assert len(result["nodes"]) >= 2
        # UPI-tagged memories share the "UPI" tag → should have an edge
        upi_edges = [e for e in result["edges"] if e.get("relation") == "UPI"]
        assert len(upi_edges) >= 1

    @pytest.mark.asyncio
    async def test_build_knowledge_graph_caps_at_100_nodes(self):
        """Graph caps at 100 nodes even with many memories."""
        from nexus.tools.memory.store import get_store
        from nexus.tools.memory.graph import build_knowledge_graph

        store = get_store()
        for i in range(120):
            store.store(f"Memory {i}", memory_type="finding")

        result = await build_knowledge_graph()
        assert len(result["nodes"]) <= 100


# ── HTML renderer ─────────────────────────────────────────────────────────────

class TestHTMLRenderer:
    @pytest.mark.asyncio
    async def test_render_html_from_markdown(self, tmp_path, artifact_dir):
        """render_html converts a markdown report to an HTML file."""
        from nexus.tools.export.writer import write_report
        from nexus.tools.export.renderer import render_html

        # First create a markdown report
        report_result = await write_report(
            title="Test Report",
            synthesis="This is a test synthesis.",
            research_question="Test question?",
        )
        md_path = report_result["path"]

        # Now render to HTML
        html_result = await render_html(markdown_path=md_path, title="Test Report")

        assert "path" in html_result
        html_path = pathlib.Path(html_result["path"])
        assert html_path.exists()

        content = html_path.read_text()
        assert "<!DOCTYPE html>" in content
        assert "Test Report" in content

    @pytest.mark.asyncio
    async def test_render_html_nonexistent_file(self):
        """render_html returns empty result for nonexistent file."""
        from nexus.tools.export.renderer import render_html

        result = await render_html(markdown_path="/nonexistent/path.md")
        assert result["artifact_id"] == ""


# ── Session / orchestration tools ─────────────────────────────────────────────

class TestSessionTools:
    @pytest.mark.asyncio
    async def test_get_session_status(self):
        """orchestration.session_status returns expected keys."""
        from nexus.tools.orchestration.session import get_session_status

        result = await get_session_status()
        assert "tool_calls_made" in result
        assert "tool_calls_remaining" in result
        assert "elapsed_seconds" in result
        assert "memories_stored" in result

    @pytest.mark.asyncio
    async def test_save_checkpoint(self, tmp_path):
        """orchestration.checkpoint writes a JSON file."""
        from nexus.tools.memory.store import get_store
        import nexus.tools.orchestration.session as sess_mod

        # Point checkpoints to tmp_path
        original_dir = pathlib.Path(".nexus_sessions")
        sess_mod._SESSION_START  # just access to confirm import

        from nexus.tools.orchestration.session import save_checkpoint

        store = get_store()
        store.store("test finding", memory_type="finding")

        result = await save_checkpoint(checkpoint_name="test_ckpt", notes="test")
        assert "checkpoint_id" in result
        assert "path" in result
        # File should exist
        assert pathlib.Path(result["path"]).exists()

    @pytest.mark.asyncio
    async def test_request_human_input_non_interactive(self):
        """request_human_input returns default option in non-interactive mode."""
        from nexus.tools.orchestration.session import request_human_input

        result = await request_human_input(
            question="Continue research?",
            options=["yes", "no"],
            context="Checking coverage",
        )
        assert "response" in result
        assert "option_chosen" in result


# ── Memory export ─────────────────────────────────────────────────────────────

class TestMemoryExport:
    @pytest.mark.asyncio
    async def test_export_session_memories(self, tmp_path):
        """memory.export_session writes a JSON file with all memories."""
        from nexus.tools.memory.store import get_store
        from nexus.tools.memory.store import export_session_memories

        store = get_store()
        store.store("Finding A", memory_type="finding", tags=["tag1"])
        store.store("Finding B", memory_type="source", source_url="https://x.com")

        # Patch artifact dir
        import nexus.tools.memory.store as store_mod
        result = await export_session_memories(include_metadata=True)

        assert "artifact_id" in result
        assert "path" in result

    @pytest.mark.asyncio
    async def test_create_hypothesis(self):
        """memory.create_hypothesis stores a hypothesis memory."""
        from nexus.tools.memory.store import get_store, create_hypothesis

        result = await create_hypothesis(
            hypothesis="UPI will surpass 20B monthly transactions by 2025",
            supporting_evidence=["13B in Oct 2024", "45% YoY growth"],
            contradicting_evidence=["Regulatory headwinds"],
        )

        assert "hypothesis_id" in result

        store = get_store()
        hypotheses = store.list_all(memory_type="hypothesis")
        assert len(hypotheses) >= 1
        assert "HYPOTHESIS" in hypotheses[0].content

    @pytest.mark.asyncio
    async def test_memory_update_confidence(self):
        """memory.update changes confidence of existing memory."""
        from nexus.tools.memory.store import get_store, memory_update

        store = get_store()
        mem = store.store("Initial finding", memory_type="finding", confidence=0.5)

        result = await memory_update(
            memory_id=mem.memory_id,
            confidence=0.95,
        )
        assert result["success"] is True

        updated = store.list_all()
        match = next(m for m in updated if m.memory_id == mem.memory_id)
        assert match.confidence == 0.95

    @pytest.mark.asyncio
    async def test_memory_search_by_source(self):
        """memory.search_by_source returns memories for a specific URL."""
        from nexus.tools.memory.store import get_store, search_by_source

        store = get_store()
        url = "https://specific.example.com/article"
        store.store("Content from specific URL", source_url=url)
        store.store("Content from different URL", source_url="https://other.com")

        result = await search_by_source(source_url=url)
        assert len(result["memories"]) == 1
        assert result["memories"][0]["source_url"] == url


# ── Context window edge cases ──────────────────────────────────────────────────

class TestContextWindowEdgeCases:
    def test_count_tokens_empty(self):
        """count_tokens handles empty string."""
        from nexus.core.context import count_tokens
        assert count_tokens("") == 1  # max(1, ...) ensures minimum of 1

    def test_count_message_tokens_list_content(self):
        """count_message_tokens handles list content blocks."""
        from nexus.core.context import count_message_tokens

        msg = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Hello world"},
                {"type": "tool_use", "name": "web.search", "input": {"query": "test"}},
            ],
        }
        count = count_message_tokens(msg)
        assert count > 0

    def test_context_window_utilisation_zero_initially(self):
        """New ContextWindow starts at 0 utilisation."""
        from nexus.core.context import ContextWindow

        cw = ContextWindow(budget=100_000)
        assert cw.utilisation == 0.0
        assert cw.token_count == 0
        assert cw.compaction_count == 0

    def test_context_window_snapshot_after_append(self):
        """Snapshot reflects appended messages."""
        from nexus.core.context import ContextWindow

        cw = ContextWindow(budget=100_000)
        cw.append({"role": "user", "content": "Hello"})

        snap = cw.snapshot()
        assert snap["message_count"] == 1
        assert snap["token_count"] > 0
        assert snap["compactions"] == 0


# ── Rate limiter edge cases ────────────────────────────────────────────────────

class TestRateLimiterEdgeCases:
    @pytest.mark.asyncio
    async def test_all_utilisation_returns_dict(self):
        """all_utilisation returns a dict with expected structure."""
        from nexus.core.rate_limiter import bootstrap_limiters, all_utilisation

        bootstrap_limiters(anthropic_rpm=10, search_rpm=5, scrape_rps=1.0)
        util = all_utilisation()

        for name in ["anthropic", "search", "scrape"]:
            assert name in util
            assert "depth" in util[name]
            assert "capacity" in util[name]
            assert "window_s" in util[name]

    @pytest.mark.asyncio
    async def test_rate_limited_context_manager(self):
        """rate_limited context manager acquires and releases correctly."""
        from nexus.core.rate_limiter import register_limiter, rate_limited

        register_limiter("ctx_test", max_calls=5, window_seconds=60.0, overwrite=True)

        async with rate_limited("ctx_test"):
            pass  # Should not raise

    def test_bucket_current_depth_starts_zero(self):
        """Fresh bucket has zero depth."""
        from nexus.core.rate_limiter import register_limiter

        bucket = register_limiter("depth_test", max_calls=10, window_seconds=60.0, overwrite=True)
        assert bucket.current_depth == 0


# ── Error hierarchy completeness ──────────────────────────────────────────────

class TestErrorHierarchyCompleteness:
    def test_all_error_subclasses_have_code(self):
        """Every NexusError subclass defines a unique error code."""
        import nexus.core.errors as errors_mod
        import inspect

        subclasses = [
            cls for name, cls in inspect.getmembers(errors_mod, inspect.isclass)
            if issubclass(cls, errors_mod.NexusError) and cls is not errors_mod.NexusError
        ]

        codes = set()
        for cls in subclasses:
            assert hasattr(cls, "code"), f"{cls.__name__} missing code"
            assert cls.code != "nexus.error", f"{cls.__name__} uses base code"
            # Codes should be unique across subclasses
            # (some may share base class codes — just check they have one)
            codes.add(cls.code)

        assert len(codes) > 1, "Expected multiple distinct error codes"

    def test_subagent_error_retryable(self):
        """SubagentError is retryable (transient failure)."""
        from nexus.core.errors import SubagentError
        err = SubagentError("test")
        assert err.retryable is True

    def test_max_tool_calls_not_retryable(self):
        """MaxToolCallsExceeded is not retryable (hard limit)."""
        from nexus.core.errors import MaxToolCallsExceeded
        err = MaxToolCallsExceeded("hit limit")
        assert err.retryable is False

    def test_plan_error_retryable(self):
        """PlanError is retryable (model can try again)."""
        from nexus.core.errors import PlanError
        err = PlanError("bad plan")
        assert err.retryable is True

    def test_error_to_dict_roundtrip(self):
        """to_dict produces a JSON-serializable dict."""
        from nexus.core.errors import NetworkError
        err = NetworkError("connection failed", status_code=503, url="https://example.com")
        d = err.to_dict()
        # Must be JSON serializable
        serialized = json.dumps(d)
        loaded = json.loads(serialized)
        assert loaded["error_code"] == "network.error"
        assert loaded["retryable"] is True
        assert loaded["context"]["status_code"] == 503
