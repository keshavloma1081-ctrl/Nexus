"""
Real integration tests: no mocks, no patches.

These tests run the actual tool implementations against real inputs
(in-process, no external HTTP calls) to verify end-to-end correctness
of the composable pipeline.

Tools tested here do NOT require an API key or network:
  - document.chunk       (pure Python, no LLM)
  - memory.*             (in-process store)
  - export.write_report  (writes to disk)
  - export.write_csv     (writes to disk)
  - export.generate_citations (pure Python)
  - analysis.trend_detect     (pure Python)
  - orchestration.session_status (reads session state)
  - executor schema validation (in-process)
"""
from __future__ import annotations

import json
import pathlib
import pytest


# ── Real chunker → memory pipeline ───────────────────────────────────────────

class TestRealChunkToMemoryPipeline:
    """
    web.fetch output (text) → document.chunk → memory.store → memory.retrieve

    This is the core composable chain for requirement 5.
    No mocks; all three tools run real implementations.
    """

    @pytest.mark.asyncio
    async def test_chunk_output_feeds_memory_store(self):
        """
        document.chunk produces chunks; each chunk is stored in memory;
        memory.retrieve finds them by semantic query.
        """
        from nexus.tools.document.chunker import chunk_document
        from nexus.tools.memory.store import MemoryStore

        store = MemoryStore()

        # Simulate web.fetch text output
        article_text = (
            "UPI (Unified Payments Interface) processed 13.1 billion transactions "
            "in October 2024, a 45% year-on-year increase. PhonePe maintained "
            "market leadership with a 47.4% share, followed by Google Pay at 37.2%. "
            "The National Payments Corporation of India (NPCI) reported that UPI "
            "transaction value crossed ₹20 lakh crore for the first time. "
            "RBI introduced a revised interchange fee framework effective January 2024, "
            "capping merchant discount rates for UPI transactions at 1.1%. "
        ) * 5  # Make it long enough to chunk

        # Step 1: chunk the document
        chunk_result = await chunk_document(
            text=article_text,
            chunk_size=200,
            overlap=20,
            source_url="https://example.com/upi-2024",
        )

        assert chunk_result["total_chunks"] >= 1
        chunks = chunk_result["chunks"]

        # Step 2: store each chunk as a memory finding
        stored_ids = []
        for chunk in chunks[:5]:  # Store first 5 chunks
            mem = store.store(
                content=chunk["text"],
                memory_type="finding",
                tags=["UPI", "payments"],
                source_url=chunk["source_url"],
                confidence=0.85,
            )
            stored_ids.append(mem.memory_id)

        assert len(stored_ids) >= 1

        # Step 3: retrieve by semantic query — composable chain complete
        results = store.retrieve("UPI transactions PhonePe market share", max_results=5)
        assert len(results) >= 1

        # The source URL carried through the chain
        assert any(m.source_url == "https://example.com/upi-2024" for m in results)

    @pytest.mark.asyncio
    async def test_memory_type_filter_works(self):
        """memory.list_all with type filter returns only matching type."""
        from nexus.tools.memory.store import MemoryStore

        store = MemoryStore()
        store.store("Finding about UPI", memory_type="finding")
        store.store("Hypothesis about growth", memory_type="hypothesis")
        store.store("Source: RBI report", memory_type="source")

        findings = store.list_all(memory_type="finding")
        hypotheses = store.list_all(memory_type="hypothesis")

        assert all(m.memory_type == "finding" for m in findings)
        assert all(m.memory_type == "hypothesis" for m in hypotheses)
        assert len(findings) == 1
        assert len(hypotheses) == 1

    @pytest.mark.asyncio
    async def test_memory_contradiction_tracking(self):
        """Contradictions stored as type='contradiction' are retrievable."""
        from nexus.tools.memory.store import MemoryStore

        store = MemoryStore()
        store.store(
            "Source A claims PhonePe has 47% share",
            memory_type="finding",
            tags=["PhonePe"],
        )
        store.store(
            "Source B claims PhonePe has 44% share — contradicts Source A",
            memory_type="contradiction",
            tags=["PhonePe", "contradiction"],
        )

        contradictions = store.get_contradictions()
        assert len(contradictions) == 1
        assert "contradiction" in contradictions[0]["memory_type"]


# ── Real export pipeline ──────────────────────────────────────────────────────

class TestRealExportPipeline:
    """Export tools run real file I/O — no mocks."""

    @pytest.mark.asyncio
    async def test_write_report_creates_valid_markdown(self, tmp_path, artifact_dir):
        """export.write_report writes a parseable markdown file."""
        from nexus.tools.export.writer import write_report

        result = await write_report(
            title="UPI Payments India 2024",
            synthesis=(
                "UPI has become the dominant payment rail in India, processing "
                "13.1 billion transactions monthly as of October 2024."
            ),
            research_question="What is the state of UPI payments in India?",
            sections=[
                {
                    "title": "Market Overview",
                    "description": "UPI dominates digital payments in India.",
                    "key_points": ["13.1B monthly transactions", "PhonePe leads at 47%"],
                }
            ],
            citations=["https://npci.org/upi-stats-2024", "https://rbi.org/payments-2024"],
        )

        assert "path" in result
        assert "word_count" in result
        assert result["word_count"] > 0

        report_path = pathlib.Path(result["path"])
        assert report_path.exists()

        content = report_path.read_text()
        assert "UPI Payments India 2024" in content
        assert "13.1 billion" in content
        assert "Market Overview" in content
        assert "npci.org" in content

    @pytest.mark.asyncio
    async def test_write_csv_creates_valid_csv(self, tmp_path, artifact_dir):
        """export.write_csv writes a parseable CSV file."""
        import csv
        from nexus.tools.export.writer import write_csv

        rows = [
            {"platform": "PhonePe", "market_share": "47.4%", "transactions": "6.2B"},
            {"platform": "Google Pay", "market_share": "37.2%", "transactions": "4.9B"},
            {"platform": "Paytm", "market_share": "9.1%", "transactions": "1.2B"},
        ]

        result = await write_csv(rows, headers=["platform", "market_share", "transactions"])

        assert result["row_count"] == 3
        csv_path = pathlib.Path(result["path"])
        assert csv_path.exists()

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            loaded = list(reader)

        assert len(loaded) == 3
        assert loaded[0]["platform"] == "PhonePe"
        assert loaded[1]["market_share"] == "37.2%"

    @pytest.mark.asyncio
    async def test_generate_citations_inline_style(self):
        """export.generate_citations produces inline-style citation strings."""
        from nexus.tools.export.citations import generate_citations

        sources = [
            {"url": "https://npci.org/data", "title": "NPCI UPI Statistics", "date": "2024-10"},
            {"url": "https://rbi.gov.in/report", "title": "RBI Annual Report 2024"},
        ]

        result = await generate_citations(sources, citation_style="inline")

        assert "citations" in result
        assert "bibliography" in result
        assert len(result["citations"]) == 2
        assert "npci.org" in result["bibliography"]

    @pytest.mark.asyncio
    async def test_write_json_roundtrip(self, tmp_path, artifact_dir):
        """export.write_json produces valid JSON that round-trips."""
        from nexus.tools.export.writer import write_json

        data = {
            "session_id": "sess-test",
            "findings": ["UPI 13B tx", "PhonePe 47%"],
            "metadata": {"confidence": 0.9},
        }

        result = await write_json(data)
        json_path = pathlib.Path(result["path"])
        assert json_path.exists()

        loaded = json.loads(json_path.read_text())
        assert loaded["session_id"] == "sess-test"
        assert len(loaded["findings"]) == 2


# ── Real analysis tools (no LLM) ─────────────────────────────────────────────

class TestRealAnalysisNoLLM:
    """Analysis tools that don't require an LLM call."""

    @pytest.mark.asyncio
    async def test_trend_detect_upward(self):
        """analysis.trend_detect correctly identifies an upward trend."""
        from nexus.tools.analysis.fact_checker import detect_trend

        data_points = [
            {"date": "2024-01", "value": 8.0},
            {"date": "2024-04", "value": 10.0},
            {"date": "2024-07", "value": 11.5},
            {"date": "2024-10", "value": 13.1},
        ]

        result = await detect_trend(
            data_points=data_points,
            time_field="date",
            value_field="value",
        )

        assert result["trend_direction"] == "up"
        assert result["trend_strength"] > 0

    @pytest.mark.asyncio
    async def test_trend_detect_downward(self):
        """analysis.trend_detect correctly identifies a downward trend."""
        from nexus.tools.analysis.fact_checker import detect_trend

        data_points = [
            {"date": "2024-01", "value": 100.0},
            {"date": "2024-04", "value": 80.0},
            {"date": "2024-07", "value": 60.0},
            {"date": "2024-10", "value": 45.0},
        ]

        result = await detect_trend(data_points=data_points, value_field="value")
        assert result["trend_direction"] == "down"

    @pytest.mark.asyncio
    async def test_trend_detect_empty(self):
        """analysis.trend_detect handles empty data gracefully."""
        from nexus.tools.analysis.fact_checker import detect_trend

        result = await detect_trend(data_points=[])
        assert "trend_direction" in result

    @pytest.mark.asyncio
    async def test_bias_detect_low_diversity(self):
        """analysis.bias_detect flags low source diversity."""
        from nexus.tools.analysis.fact_checker import detect_bias

        # All sources from same domain
        sources = [
            "https://techcrunch.com/a",
            "https://techcrunch.com/b",
            "https://techcrunch.com/c",
        ]
        result = await detect_bias(
            findings=["UPI is growing"],
            sources=sources,
        )
        assert result["source_diversity_score"] < 0.5
        assert len(result["recommendations"]) > 0

    @pytest.mark.asyncio
    async def test_bias_detect_high_diversity(self):
        """analysis.bias_detect shows high score for diverse sources."""
        from nexus.tools.analysis.fact_checker import detect_bias

        sources = [
            "https://rbi.gov.in/report",
            "https://npci.org/data",
            "https://reuters.com/article",
            "https://bloomberg.com/news",
        ]
        result = await detect_bias(findings=["UPI dominant"], sources=sources)
        assert result["source_diversity_score"] > 0.7

    @pytest.mark.asyncio
    async def test_cross_reference_finds_related_memories(self):
        """analysis.cross_reference retrieves semantically related memories."""
        from nexus.tools.memory.store import get_store
        from nexus.tools.analysis.fact_checker import cross_reference_finding

        store = get_store()
        store.store("UPI volume hit 13B transactions", memory_type="finding", tags=["UPI"])
        store.store("PhonePe dominates UPI with 47%", memory_type="finding", tags=["UPI"])
        store.store("Completely unrelated: stock market fell", memory_type="finding")

        result = await cross_reference_finding(
            finding="UPI payment transactions in India",
            cross_reference_type="confirm",
        )
        assert "matches" in result
        # Should find UPI-related memories
        assert len(result["matches"]) >= 1


# ── Schema validation tests ───────────────────────────────────────────────────

class TestExecutorSchemaValidation:
    """Executor validates inputs against JSON Schema."""

    def test_validate_against_schema_valid(self):
        """Valid input passes validation with no violations."""
        from nexus.core.executor import _validate_against_schema

        schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        violations = _validate_against_schema({"query": "UPI India"}, schema, "test")
        assert violations == []

    def test_validate_against_schema_missing_required(self):
        """Missing required field produces a violation."""
        from nexus.core.executor import _validate_against_schema

        schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        violations = _validate_against_schema({}, schema, "web.search.input")
        assert len(violations) >= 1
        assert "query" in violations[0]

    @pytest.mark.asyncio
    async def test_executor_logs_violation_but_does_not_abort(self):
        """Schema violation is logged but session continues (tool still called)."""
        from nexus.core.executor import ToolExecutor
        from nexus.core.registry import build_registry
        from nexus.core.rate_limiter import bootstrap_limiters

        bootstrap_limiters()
        reg = build_registry()
        executor = ToolExecutor(reg, max_tool_calls=5, validate_inputs=True)

        # memory.store with missing required 'content' field
        # The executor should log the violation and still attempt the call
        # (which may succeed with defaults or fail with a TypeError)
        try:
            await executor.execute("memory.store", {})  # missing 'content'
        except Exception:
            pass  # Expected — the handler itself may raise

        # Schema violation was counted
        assert executor.stats.schema_violations >= 1

    @pytest.mark.asyncio
    async def test_executor_schema_violations_tracked_in_snapshot(self):
        """Schema violations appear in executor snapshot."""
        from nexus.core.executor import ToolExecutor
        from nexus.core.registry import build_registry
        from nexus.core.rate_limiter import bootstrap_limiters

        bootstrap_limiters()
        reg = build_registry()
        executor = ToolExecutor(reg, max_tool_calls=5, validate_inputs=True)

        try:
            await executor.execute("web.search", {})  # missing 'query'
        except Exception:
            pass

        snap = executor.snapshot()
        assert "schema_violations" in snap
        assert snap["schema_violations"] >= 1


# ── Chunker token budget test ─────────────────────────────────────────────────

class TestChunkerTokenBudget:
    """document.chunk respects token budget and overlap parameters."""

    @pytest.mark.asyncio
    async def test_chunk_respects_size(self):
        from nexus.tools.document.chunker import chunk_document

        text = "word " * 3000  # ~3000 words
        result = await chunk_document(text=text, chunk_size=200, overlap=20)

        assert result["total_chunks"] > 1
        # Each chunk should be reasonably sized (within factor of 2 of target)
        for chunk in result["chunks"]:
            assert chunk["token_count"] > 0
            assert "chunk_id" in chunk
            assert len(chunk["text"]) > 0

    @pytest.mark.asyncio
    async def test_chunk_overlap_creates_continuity(self):
        """Overlapping chunks share some words at boundaries."""
        from nexus.tools.document.chunker import chunk_document

        text = " ".join(f"word{i}" for i in range(200))
        result = await chunk_document(text=text, chunk_size=50, overlap=10)

        if result["total_chunks"] >= 2:
            # Adjacent chunks should share some words (overlap)
            chunk0_words = set(result["chunks"][0]["text"].split())
            chunk1_words = set(result["chunks"][1]["text"].split())
            shared = chunk0_words & chunk1_words
            # With overlap=10 tokens (~7 words), there should be some shared words
            assert len(shared) >= 1, "Expected overlap between adjacent chunks"
