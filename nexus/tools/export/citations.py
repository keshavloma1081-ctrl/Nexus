"""Citation generator."""
from __future__ import annotations
from typing import Any
from urllib.parse import urlparse

async def generate_citations(
    sources: list[Any],
    citation_style: str = "inline",
) -> dict[str, Any]:
    citations = []
    for src in sources:
        if isinstance(src, dict):
            url = src.get("url", src.get("source_url", ""))
            title = src.get("title", urlparse(url).netloc if url else "Unknown source")
            date = src.get("date", src.get("published_date", ""))
            if citation_style == "apa":
                citations.append(f"{title}. ({date}). Retrieved from {url}")
            else:
                citations.append(f"[{title}]({url})" + (f" ({date})" if date else ""))
        elif isinstance(src, str):
            citations.append(src)

    bibliography = "\n".join(f"{i+1}. {c}" for i, c in enumerate(citations))
    return {"citations": citations, "bibliography": bibliography}
