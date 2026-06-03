"""
Integration tests: verify tool composability chains (requirement 5).

These tests run the actual tool implementations against real inputs
(or controlled stubs) to verify that output from one tool is valid
input to the next in the chain.
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch


# ── web.fetch → document.chunk → document.summarise pipeline ─────────────────

class TestFetchChunkPipeline:
    """web.fetch output → document.chunk → document.summarise."""

    @pytest.mark.asyncio
    async def test_chunk_consumes_fetch_output(self):
        """document.chunk must accept web.fetch output's 'text' field."""
        from nexus.tools.document.chunker import chunk_document

        # Simulate web.fetch output
        fetch_output = {
            "url": "https://example.com",
            "title": "Test Article",
            "text": "This is a test document. " * 200,
            "author": "Test Author",
            "published_date": "2024-01-01",
            "word_count": 1000,
            "links": [],
        }

        # document.chunk consumes fetch_output["text"] + fetch_output["url"]
        chunk_result = await chunk_document(
            text=fetch_output["text"],
            chunk_size=100,
            overlap=10,
            source_url=fetch_output["url"],
        )

        assert chunk_result["total_chunks"] > 0
        # Each chunk carries source_url forward
        for chunk in chunk_result["chunks"]:
            assert chunk["source_url"] == fetch_output["url"]
            assert "chunk_id" in chunk
            assert "text" in chunk
            assert "token_count" in chunk

    @pytest.mark.asyncio
    async def test_summarise_consumes_fetch_output(self):
        """document.summarise must accept web.fetch 'text' output."""
        mock_response = AsyncMock()
        mock_response.content = [AsyncMock(text='{"summary": "test summary", "key_points": ["point 1"]}')]

        with patch("anthropic.AsyncAnthropic") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            from nexus.tools.document.summariser import summarise_document

            fetch_text = "This is important financial news. " * 100
            result = await summarise_document(
                text=fetch_text,
                target_length="bullet_points",
                source_url="https://example.com/news",
            )

        assert "summary" in result
        assert "key_points" in result
        assert "source_url" in result
        assert result["source_url"] == "https://example.com/news"


# ── memory.store → memory.retrieve → analysis.synthesise pipeline ─────────────

class TestMemoryPipeline:
    """memory.store → memory.retrieve → analysis.synthesise."""

    @pytest.mark.asyncio
    async def test_retrieve_consumes_store_output(self):
        """memory.retrieve must return memories stored by memory.store."""
        from nexus.tools.memory.store import MemoryStore
        store = MemoryStore()

        # Store several findings
        findings = [
            "UPI transactions grew 50% YoY in India",
            "PhonePe leads with 47% market share",
            "Google Pay holds 37% of UPI market",
        ]

        memory_ids = []
        for finding in findings:
            mem = store.store(finding, memory_type="finding", tags=["UPI", "India"])
            memory_ids.append(mem.memory_id)

        # Retrieve should find relevant memories
        results = store.retrieve("UPI market share India", max_results=5)
        assert len(results) >= 2
        # All results should be the ones we stored
        result_ids = {r.memory_id for r in results}
        assert any(mid in result_ids for mid in memory_ids)

    @pytest.mark.asyncio
    async def test_synthesise_consumes_retrieve_output(self):
        """analysis.synthesise accepts list of finding strings from memory.retrieve."""
        mock_response = AsyncMock()
        mock_response.content = [AsyncMock(text=(
            '{"synthesis": "UPI market is growing rapidly", '
            '"confidence_level": "high", "evidence_gaps": ["rural adoption data"]}'
        ))]

        with patch("anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            from nexus.tools.analysis.synthesiser import synthesise_findings

            # This is what memory.retrieve returns, extracted as strings
            findings = [
                "UPI transactions grew 50% YoY in India",
                "PhonePe leads with 47% market share",
            ]
            result = await synthesise_findings(
                findings=findings,
                research_question="What is the state of UPI in India?",
                synthesis_style="structured",
            )

        assert "synthesis" in result
        assert "confidence_level" in result
        assert "evidence_gaps" in result
        assert isinstance(result["evidence_gaps"], list)


# ── Subagent isolation test ───────────────────────────────────────────────────

class TestSubagentIsolation:
    """Verify subagent has isolated context (requirement 2)."""

    @pytest.mark.asyncio
    async def test_subagent_result_structure(self):
        """SubagentResult must carry all required fields."""
        from nexus.agents.subagent import SubagentResult

        result = SubagentResult(
            subagent_id="sa-test01",
            task="Test task",
            success=True,
            result={"findings": ["test finding"], "sources": [], "summary": "test"},
            tool_calls_made=3,
            elapsed_seconds=5.2,
        )
        d = result.to_dict()
        assert d["subagent_id"] == "sa-test01"
        assert d["success"] is True
        assert "findings" in d["result"]
        assert d["tool_calls_made"] == 3

    @pytest.mark.asyncio
    async def test_subagent_scoped_tools(self):
        """Subagent must only have access to allowed_tools, not all registry tools."""
        # The scoped tools are passed to the subagent's anthropic_tools() call
        # We verify by checking the _FACT_CHECKER_TOOLS list is a strict subset
        from nexus.tools.orchestration.subagent import _FACT_CHECKER_TOOLS
        from nexus.core.registry import build_registry

        reg = build_registry()
        all_tool_names = set(s.name for s in reg.all_specs())

        # All scoped tools must exist in the registry
        for tool in _FACT_CHECKER_TOOLS:
            assert tool in all_tool_names, f"Tool {tool} in scope but not in registry"

        # Scoped tools must be a strict subset
        assert set(_FACT_CHECKER_TOOLS) < all_tool_names


# ── Web search → web fetch composability ─────────────────────────────────────

class TestWebComposability:
    @pytest.mark.asyncio
    async def test_search_output_feeds_fetch(self):
        """web.search 'url' field is valid input for web.fetch 'url' parameter."""
        # Validate schema compatibility without making real HTTP calls
        from nexus.core.registry import build_registry

        reg = build_registry()
        search_spec = reg.get("web.search")
        fetch_spec = reg.get("web.fetch")

        # web.search outputs results[].url
        search_output_schema = search_spec.output_schema
        assert "results" in search_output_schema["properties"]

        # web.fetch requires url as input
        fetch_input_schema = fetch_spec.input_schema
        assert "url" in fetch_input_schema["required"]

        # The url field from search.results[].url → fetch.url is the composition point
        result_item_schema = (
            search_output_schema["properties"]["results"]
            .get("items", {})
            .get("properties", {})
        )
        assert "url" in result_item_schema


# ── Export pipeline ───────────────────────────────────────────────────────────

class TestExportPipeline:
    @pytest.mark.asyncio
    async def test_write_report_creates_file(self, tmp_path, monkeypatch):
        """export.write_report creates a markdown file with correct structure."""
        monkeypatch.setenv("NEXUS_ARTIFACT_DIR", str(tmp_path))

        # Patch artifact_dir to use tmp_path
        import nexus.tools.export.writer as writer_module
        original = writer_module._artifact_dir

        def _patched():
            return tmp_path

        writer_module._artifact_dir = _patched

        try:
            from nexus.tools.export.writer import write_report
            result = await write_report(
                title="Test Report",
                synthesis="This is the synthesis.",
                research_question="What is X?",
                citations=["https://example.com/source-1"],
            )
        finally:
            writer_module._artifact_dir = original

        assert "path" in result
        assert "word_count" in result
        import pathlib
        content = pathlib.Path(result["path"]).read_text()
        assert "Test Report" in content
        assert "This is the synthesis." in content

    @pytest.mark.asyncio
    async def test_write_csv_creates_file(self, tmp_path, monkeypatch):
        import nexus.tools.export.writer as writer_module
        original = writer_module._artifact_dir

        def _patched():
            return tmp_path

        writer_module._artifact_dir = _patched
        try:
            from nexus.tools.export.writer import write_csv
            rows = [{"name": "Alice", "score": 0.9}, {"name": "Bob", "score": 0.7}]
            result = await write_csv(rows, filename="test.csv")
            assert result["row_count"] == 2
        finally:
            writer_module._artifact_dir = original
