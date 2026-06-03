"""Unit tests for core NEXUS components."""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── ContextWindow tests ───────────────────────────────────────────────────────

class TestContextWindow:
    def test_append_and_count(self):
        from nexus.core.context import ContextWindow
        cw = ContextWindow(budget=100_000)
        msg = {"role": "user", "content": "hello world"}
        cw.append(msg)
        assert cw.token_count > 0
        assert len(cw.messages()) == 1

    def test_compaction_triggered(self):
        from nexus.core.context import ContextWindow
        # Small budget to force compaction
        cw = ContextWindow(budget=500, warn_at=0.5, tail_messages=2)
        for i in range(10):
            cw.append({"role": "user", "content": f"message {i} " * 20})
            try:
                cw.append({"role": "assistant", "content": f"response {i} " * 20})
            except Exception:
                break
        assert cw.compaction_count > 0

    def test_snapshot_keys(self):
        from nexus.core.context import ContextWindow
        cw = ContextWindow(budget=50_000)
        snap = cw.snapshot()
        assert "token_count" in snap
        assert "utilisation" in snap
        assert "compactions" in snap

    def test_budget_exceeded_raises(self):
        from nexus.core.context import ContextWindow, count_tokens
        from nexus.core.errors import ContextBudgetExceeded
        cw = ContextWindow(budget=50, warn_at=2.0)  # warn_at > 1 means never compact
        with pytest.raises(ContextBudgetExceeded):
            for _ in range(20):
                cw.append({"role": "user", "content": "a " * 50})


# ── Rate limiter tests ────────────────────────────────────────────────────────

class TestRateLimiter:
    def test_register_and_get(self):
        from nexus.core.rate_limiter import register_limiter, get_limiter
        register_limiter("test_unit", max_calls=10, window_seconds=60.0, overwrite=True)
        bucket = get_limiter("test_unit")
        assert bucket.max_calls == 10

    def test_unknown_limiter_raises(self):
        from nexus.core.rate_limiter import get_limiter
        with pytest.raises(KeyError):
            get_limiter("does_not_exist_xyz")

    @pytest.mark.asyncio
    async def test_acquire_within_limit(self):
        from nexus.core.rate_limiter import register_limiter
        bucket = register_limiter("test_acquire", max_calls=5, window_seconds=1.0, overwrite=True)
        for _ in range(5):
            waited = await bucket.acquire()
            assert waited >= 0

    def test_utilisation_reporting(self):
        from nexus.core.rate_limiter import register_limiter, all_utilisation
        register_limiter("test_util", max_calls=20, window_seconds=60.0, overwrite=True)
        util = all_utilisation()
        assert "test_util" in util
        assert "depth" in util["test_util"]


# ── Error hierarchy tests ─────────────────────────────────────────────────────

class TestErrors:
    def test_nexus_error_base(self):
        from nexus.core.errors import NexusError
        err = NexusError("test", context={"k": "v"})
        d = err.to_dict()
        assert d["error_code"] == "nexus.error"
        assert d["context"] == {"k": "v"}

    def test_network_error_retryable(self):
        from nexus.core.errors import NetworkError
        err = NetworkError("fail", status_code=503, url="https://example.com")
        assert err.retryable is True
        assert err.status_code == 503

    def test_auth_error_not_retryable(self):
        from nexus.core.errors import AuthError
        err = AuthError("forbidden", status_code=403)
        assert err.retryable is False

    def test_tool_not_found_not_retryable(self):
        from nexus.core.errors import ToolNotFoundError
        err = ToolNotFoundError("no such tool")
        assert err.retryable is False


# ── Tool registry tests ───────────────────────────────────────────────────────

class TestToolRegistry:
    def test_registry_has_50_plus_tools(self):
        from nexus.core.registry import build_registry
        reg = build_registry()
        assert len(reg) >= 50

    def test_registry_has_4_plus_namespaces(self):
        from nexus.core.registry import build_registry
        reg = build_registry()
        ns = reg.by_namespace()
        assert len(ns) >= 4

    def test_all_namespaces_present(self):
        from nexus.core.registry import build_registry
        reg = build_registry()
        ns = set(reg.by_namespace().keys())
        required = {"web", "document", "memory", "analysis", "export", "orchestration"}
        assert required.issubset(ns)

    def test_tool_lookup(self):
        from nexus.core.registry import build_registry
        reg = build_registry()
        spec = reg.get("web.search")
        assert spec.name == "web.search"
        assert spec.namespace == "web"

    def test_tool_not_found_raises(self):
        from nexus.core.registry import build_registry
        from nexus.core.errors import ToolNotFoundError
        reg = build_registry()
        with pytest.raises(ToolNotFoundError):
            reg.get("nonexistent.tool")

    def test_anthropic_tools_format(self):
        from nexus.core.registry import build_registry
        reg = build_registry()
        tools = reg.anthropic_tools()
        assert len(tools) >= 50
        for t in tools:
            assert "name" in t
            assert "description" in t
            assert "input_schema" in t

    def test_duplicate_registration_raises(self):
        from nexus.core.registry import ToolRegistry, ToolSpec
        reg = ToolRegistry()
        spec = ToolSpec(
            name="test.tool", namespace="test",
            description="test", input_schema={"type": "object", "properties": {}},
            output_schema={"type": "object", "properties": {}},
            handler_module="nexus.tools.web.search", handler_fn="web_search",
        )
        reg.register(spec)
        with pytest.raises(ValueError):
            reg.register(spec)


# ── Memory store tests ────────────────────────────────────────────────────────

class TestMemoryStore:
    def setup_method(self):
        from nexus.tools.memory.store import MemoryStore
        self.store = MemoryStore()

    def test_store_and_retrieve(self):
        self.store.store("Python is a programming language", memory_type="fact")
        results = self.store.retrieve("programming language")
        assert len(results) > 0
        assert "Python" in results[0].content

    def test_delete(self):
        mem = self.store.store("to be deleted")
        assert self.store.delete(mem.memory_id) is True
        assert self.store.delete(mem.memory_id) is False

    def test_update(self):
        mem = self.store.store("original content", confidence=0.5)
        self.store.update(mem.memory_id, confidence=0.9)
        updated = self.store.retrieve("original content")[0]
        assert updated.confidence == 0.9

    def test_list_all_by_type(self):
        self.store.store("finding one", memory_type="finding")
        self.store.store("source one", memory_type="source")
        findings = self.store.list_all(memory_type="finding")
        assert all(m.memory_type == "finding" for m in findings)

    def test_search_by_source(self):
        url = "https://example.com/article"
        self.store.store("content from article", source_url=url)
        results = self.store.search_by_source(url)
        assert len(results) >= 1

    def test_export(self):
        self.store.store("export test", memory_type="fact")
        exported = self.store.export()
        assert len(exported) >= 1
        assert "memory_id" in exported[0]
        assert "embedding" not in exported[0]


# ── Document chunker tests ────────────────────────────────────────────────────

class TestChunker:
    @pytest.mark.asyncio
    async def test_chunk_basic(self):
        from nexus.tools.document.chunker import chunk_document
        text = "word " * 2000
        result = await chunk_document(text, chunk_size=200, overlap=20)
        assert result["total_chunks"] > 1
        assert all("chunk_id" in c for c in result["chunks"])

    @pytest.mark.asyncio
    async def test_chunk_empty(self):
        from nexus.tools.document.chunker import chunk_document
        result = await chunk_document("")
        assert result["total_chunks"] == 0


# ── Executor tests ────────────────────────────────────────────────────────────

class TestExecutor:
    @pytest.mark.asyncio
    async def test_max_calls_exceeded(self):
        from nexus.core.executor import ToolExecutor
        from nexus.core.registry import build_registry
        from nexus.core.errors import MaxToolCallsExceeded

        reg = build_registry()
        executor = ToolExecutor(registry=reg, max_tool_calls=0)
        with pytest.raises(MaxToolCallsExceeded):
            await executor.execute("web.search", {"query": "test"})

    @pytest.mark.asyncio
    async def test_tool_not_found(self):
        from nexus.core.executor import ToolExecutor
        from nexus.core.registry import build_registry
        from nexus.core.errors import ToolNotFoundError

        reg = build_registry()
        executor = ToolExecutor(registry=reg, max_tool_calls=10)
        with pytest.raises(ToolNotFoundError):
            await executor.execute("nonexistent.tool", {})
