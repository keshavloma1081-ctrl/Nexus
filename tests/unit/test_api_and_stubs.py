"""
Tests targeting the remaining 0%-coverage modules.
All pure-Python; no LLM or network calls.
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── Re-export stub modules ────────────────────────────────────────────────────

class TestReExportStubs:
    """Verify all stub re-export modules import correctly."""

    def test_analysis_bias_imports(self):
        from nexus.tools.analysis.bias import detect_bias
        assert callable(detect_bias)

    def test_analysis_competitive_imports(self):
        from nexus.tools.analysis.competitive import build_competitive_map
        assert callable(build_competitive_map)

    def test_analysis_risk_imports(self):
        from nexus.tools.analysis.risk import assess_risks
        assert callable(assess_risks)

    def test_analysis_trend_imports(self):
        from nexus.tools.analysis.trend import detect_trend
        assert callable(detect_trend)

    def test_analysis_cross_reference_imports(self):
        from nexus.tools.analysis.cross_reference import cross_reference_finding
        assert callable(cross_reference_finding)

    def test_document_compare_imports(self):
        from nexus.tools.document.compare import compare_documents
        assert callable(compare_documents)

    def test_document_scorer_imports(self):
        from nexus.tools.document.scorer import score_relevance
        assert callable(score_relevance)

    def test_document_translate_imports(self):
        from nexus.tools.document.translate import translate_document
        assert callable(translate_document)

    def test_orchestration_planner_imports(self):
        from nexus.tools.orchestration.planner import (
            decompose_question, plan_research, evaluate_plan, merge_results
        )
        assert all(callable(f) for f in [decompose_question, plan_research, evaluate_plan, merge_results])


# ── API app smoke (no server startup) ─────────────────────────────────────────

class TestAPIApp:
    """Test FastAPI app routes can be imported and registered."""

    def test_app_imports(self):
        """The FastAPI app object can be imported."""
        from nexus.api.app import app
        assert app is not None
        assert app.title == "NEXUS Research Agent"

    def test_app_has_expected_routes(self):
        """Core routes are registered on the app."""
        from nexus.api.app import app
        routes = {r.path for r in app.routes}
        assert "/health" in routes
        assert "/tools" in routes
        assert "/research" in routes
        assert "/rate-limits" in routes
        assert "/registry/summary" in routes

    @pytest.mark.asyncio
    async def test_health_endpoint(self):
        """GET /health returns tool count and namespace list."""
        from httpx import AsyncClient, ASGITransport
        from nexus.api.app import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["tools"] >= 50
        assert "namespaces" in data

    @pytest.mark.asyncio
    async def test_tools_endpoint(self):
        """GET /tools returns all registered tools."""
        from httpx import AsyncClient, ASGITransport
        from nexus.api.app import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/tools")

        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 50
        assert len(data["tools"]) >= 50

    @pytest.mark.asyncio
    async def test_tools_namespace_filter(self):
        """GET /tools?namespace=web returns only web tools."""
        from httpx import AsyncClient, ASGITransport
        from nexus.api.app import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/tools?namespace=web")

        assert response.status_code == 200
        data = response.json()
        assert all(t["namespace"] == "web" for t in data["tools"])

    @pytest.mark.asyncio
    async def test_tools_invalid_namespace_404(self):
        """GET /tools?namespace=nonexistent returns 404."""
        from httpx import AsyncClient, ASGITransport
        from nexus.api.app import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/tools?namespace=nonexistent")

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_rate_limits_endpoint(self):
        """GET /rate-limits returns limiter utilisation."""
        from httpx import AsyncClient, ASGITransport
        from nexus.api.app import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/rate-limits")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)

    @pytest.mark.asyncio
    async def test_registry_summary_endpoint(self):
        """GET /registry/summary returns total tools and namespace breakdown."""
        from httpx import AsyncClient, ASGITransport
        from nexus.api.app import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/registry/summary")

        assert response.status_code == 200
        data = response.json()
        assert "total_tools" in data
        assert "namespaces" in data
        assert data["total_tools"] >= 50

    @pytest.mark.asyncio
    async def test_session_status_in_api(self):
        """GET /research/{nonexistent} returns 404."""
        from httpx import AsyncClient, ASGITransport
        from nexus.api.app import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/research/nonexistent-session-id")

        assert response.status_code == 404


# ── Document sentiment / compare / scorer (LLM-mocked) ────────────────────────

class TestDocumentToolsMocked:
    """LLM-dependent document tools with mocked Anthropic client."""

    @pytest.mark.asyncio
    async def test_detect_sentiment(self, mock_anthropic_end_turn):
        """document.detect_sentiment returns sentiment fields."""
        mock_cls, client, resp = mock_anthropic_end_turn
        import json
        resp.content = [MagicMock(text=json.dumps({
            "overall_sentiment": "positive",
            "sentiment_score": 0.8,
            "tone_labels": ["optimistic", "growth-oriented"],
        }))]

        from nexus.tools.document.sentiment import detect_sentiment
        result = await detect_sentiment(
            text="UPI is growing rapidly and transforming payments in India.",
            granularity="document",
        )

        assert result["overall_sentiment"] == "positive"
        assert result["sentiment_score"] == 0.8
        assert "optimistic" in result["tone_labels"]

    @pytest.mark.asyncio
    async def test_compare_documents(self, mock_anthropic_end_turn):
        """document.compare returns agreements and contradictions."""
        mock_cls, client, resp = mock_anthropic_end_turn
        import json
        resp.content = [MagicMock(text=json.dumps({
            "agreements": ["Both say UPI is growing"],
            "contradictions": ["A says 47%, B says 44%"],
            "unique_to_a": ["RBI data"],
            "unique_to_b": ["NPCI data"],
        }))]

        from nexus.tools.document.sentiment import compare_documents
        result = await compare_documents(
            text_a="UPI grew 45% YoY. PhonePe has 47% share.",
            text_b="UPI grew 45% YoY. PhonePe has 44% share.",
        )

        assert len(result["agreements"]) >= 1
        assert len(result["contradictions"]) >= 1

    @pytest.mark.asyncio
    async def test_score_relevance(self, mock_anthropic_end_turn):
        """document.score_relevance returns 0-1 score."""
        mock_cls, client, resp = mock_anthropic_end_turn
        import json
        resp.content = [MagicMock(text=json.dumps({
            "relevance_score": 0.92,
            "reasoning": "Directly addresses UPI payments in India.",
        }))]

        from nexus.tools.document.sentiment import score_relevance
        result = await score_relevance(
            text="UPI processed 13B transactions in October 2024.",
            research_question="What is the state of UPI payments in India?",
        )

        assert 0.0 <= result["relevance_score"] <= 1.0
        assert "reasoning" in result

    @pytest.mark.asyncio
    async def test_translate_document(self, mock_anthropic_end_turn):
        """document.translate returns translated text."""
        mock_cls, client, resp = mock_anthropic_end_turn
        import json
        resp.content = [MagicMock(text=json.dumps({
            "translated_text": "UPI processed 13 billion transactions.",
            "detected_language": "hi",
        }))]

        from nexus.tools.document.sentiment import translate_document
        result = await translate_document(
            text="UPI ne 13 arab transactions process ki.",
            source_language="auto",
        )

        assert "translated_text" in result
        assert "detected_language" in result


# ── Web academic (mocked HTTP) ────────────────────────────────────────────────

class TestWebAcademic:
    @pytest.mark.asyncio
    async def test_search_academic_stub_on_error(self):
        """search_academic returns stub result on HTTP error."""
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_response = MagicMock()
            mock_response.status_code = 503
            mock_response.json = MagicMock(return_value={"data": []})
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            from nexus.tools.web.academic import search_academic
            result = await search_academic(query="UPI payments India")

        assert "papers" in result

    @pytest.mark.asyncio
    async def test_search_academic_parses_ss_response(self):
        """search_academic parses Semantic Scholar response format."""
        mock_data = {
            "data": [
                {
                    "paperId": "abc123",
                    "title": "UPI and Digital Payments in India",
                    "abstract": "This paper studies UPI adoption.",
                    "year": 2024,
                    "authors": [{"name": "Alice"}, {"name": "Bob"}],
                }
            ]
        }
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json = MagicMock(return_value=mock_data)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            from nexus.tools.web.academic import search_academic
            result = await search_academic(query="UPI payments")

        assert len(result["papers"]) == 1
        assert result["papers"][0]["title"] == "UPI and Digital Payments in India"
        assert result["papers"][0]["year"] == 2024
