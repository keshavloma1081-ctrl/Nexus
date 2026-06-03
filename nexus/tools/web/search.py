"""
Web search implementation.

Primary: Brave Search API
Fallback: Serper (Google wrapper)
Stub fallback: returns clearly-labelled stub results if no API key is configured
(allows tests to run without credentials)
"""
from __future__ import annotations

import os
from typing import Any

import httpx

from nexus.core.config import get_settings
from nexus.core.errors import AuthError, NetworkError, RateLimitError
from nexus.core.logging import get_logger
from nexus.core.retry import with_retries

log = get_logger(__name__)
settings = get_settings()

_BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
_SERPER_URL = "https://google.serper.dev/search"
_NEWS_SERPER_URL = "https://google.serper.dev/news"


def _brave_key() -> str | None:
    return (
        settings.brave_api_key.get_secret_value()
        if settings.brave_api_key
        else os.getenv("BRAVE_API_KEY")
    )


def _serper_key() -> str | None:
    return (
        settings.serper_api_key.get_secret_value()
        if settings.serper_api_key
        else os.getenv("SERPER_API_KEY")
    )


@with_retries(max_attempts=3)
async def web_search(
    query: str,
    max_results: int = 10,
    date_restrict: str | None = None,
    site_restrict: str | None = None,
) -> dict[str, Any]:
    """Search the web. Tries Brave first, then Serper, then returns a stub."""

    brave_key = _brave_key()
    serper_key = _serper_key()

    if brave_key:
        return await _brave_search(query, max_results, date_restrict, site_restrict, brave_key)
    if serper_key:
        return await _serper_search(query, max_results, serper_key)

    log.warning("web_search.no_api_key_configured", query=query[:60])
    return _stub_results(query, max_results)


async def _brave_search(
    query: str,
    max_results: int,
    date_restrict: str | None,
    site_restrict: str | None,
    api_key: str,
) -> dict[str, Any]:
    if site_restrict:
        query = f"site:{site_restrict} {query}"

    params: dict[str, Any] = {"q": query, "count": min(max_results, 20)}
    if date_restrict:
        params["freshness"] = _brave_freshness(date_restrict)

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            _BRAVE_URL,
            params=params,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": api_key,
            },
        )

    if resp.status_code == 401:
        raise AuthError("Invalid Brave API key", status_code=401)
    if resp.status_code == 429:
        raise RateLimitError("Brave Search rate limit hit", status_code=429)
    if resp.status_code >= 400:
        raise NetworkError(
            f"Brave Search returned {resp.status_code}", status_code=resp.status_code
        )

    data = resp.json()
    results = []
    for item in data.get("web", {}).get("results", [])[:max_results]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("description", ""),
            "score": item.get("relevance_score", 0.5),
        })

    return {"results": results, "total_found": len(results), "query": query}


async def _serper_search(
    query: str, max_results: int, api_key: str
) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            _SERPER_URL,
            json={"q": query, "num": min(max_results, 10)},
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        )

    if resp.status_code == 401:
        raise AuthError("Invalid Serper API key", status_code=401)
    if resp.status_code == 429:
        raise RateLimitError("Serper rate limit hit", status_code=429)
    if resp.status_code >= 400:
        raise NetworkError(f"Serper returned {resp.status_code}", status_code=resp.status_code)

    data = resp.json()
    results = []
    for item in data.get("organic", [])[:max_results]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": item.get("snippet", ""),
            "score": 0.7,
        })

    return {"results": results, "total_found": len(results), "query": query}


@with_retries(max_attempts=3)
async def search_news(
    query: str,
    max_results: int = 10,
    from_date: str | None = None,
    language: str = "en",
) -> dict[str, Any]:
    """Search news articles. Uses Serper news endpoint if available."""
    serper_key = _serper_key()
    if not serper_key:
        log.warning("search_news.no_api_key", query=query[:60])
        return _stub_news(query, max_results)

    async with httpx.AsyncClient(timeout=15.0) as client:
        payload: dict[str, Any] = {"q": query, "num": min(max_results, 10), "hl": language}
        if from_date:
            payload["tbs"] = f"cdr:1,cd_min:{from_date}"
        resp = await client.post(
            _NEWS_SERPER_URL,
            json=payload,
            headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
        )

    if resp.status_code >= 400:
        raise NetworkError(f"Serper news returned {resp.status_code}", status_code=resp.status_code)

    data = resp.json()
    articles = [
        {
            "title": a.get("title", ""),
            "url": a.get("link", ""),
            "snippet": a.get("snippet", ""),
            "date": a.get("date", ""),
            "source": a.get("source", ""),
        }
        for a in data.get("news", [])[:max_results]
    ]
    return {"articles": articles, "query": query}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _brave_freshness(date_restrict: str) -> str:
    mapping = {
        "d1": "pd", "d7": "pw", "m1": "pm", "m3": "pm",  # pm = past month
        "y1": "py",
    }
    return mapping.get(date_restrict, "pw")


def _stub_results(query: str, n: int) -> dict[str, Any]:
    """Return clearly-labelled stub results when no API key is available."""
    return {
        "results": [
            {
                "title": f"[STUB] Result {i+1} for: {query}",
                "url": f"https://example.com/stub/{i+1}",
                "snippet": "No API key configured. This is a stub result.",
                "score": 0.0,
            }
            for i in range(min(n, 3))
        ],
        "total_found": 0,
        "query": query,
        "_stub": True,
    }


def _stub_news(query: str, n: int) -> dict[str, Any]:
    return {
        "articles": [
            {
                "title": f"[STUB] News {i+1} for: {query}",
                "url": f"https://example.com/news/{i+1}",
                "snippet": "No API key configured.",
                "date": "2024-01-01",
                "source": "stub",
            }
            for i in range(min(n, 3))
        ],
        "query": query,
        "_stub": True,
    }
