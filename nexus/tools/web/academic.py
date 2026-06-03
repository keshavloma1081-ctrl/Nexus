"""Academic search via Semantic Scholar API."""
from __future__ import annotations
from typing import Any
import httpx
from nexus.core.errors import NetworkError
from nexus.core.retry import with_retries

_SS_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

@with_retries(max_attempts=3)
async def search_academic(
    query: str,
    max_results: int = 5,
    year_from: int | None = None,
    fields: list[str] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "query": query,
        "limit": min(max_results, 10),
        "fields": "title,abstract,year,authors,externalIds,openAccessPdf",
    }
    if year_from:
        params["year"] = f"{year_from}-"

    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(_SS_URL, params=params)

    if resp.status_code >= 400:
        return {"papers": [], "_error": f"HTTP {resp.status_code}"}

    data = resp.json()
    papers = []
    for p in data.get("data", [])[:max_results]:
        papers.append({
            "title": p.get("title", ""),
            "abstract": (p.get("abstract") or "")[:500],
            "year": p.get("year"),
            "authors": [a.get("name") for a in p.get("authors", [])[:3]],
            "url": f"https://www.semanticscholar.org/paper/{p.get('paperId', '')}",
        })
    return {"papers": papers}
