"""
Web fetch: retrieves and cleans page content.

This is the primary composable tool in NEXUS:
  web.search → web.fetch → document.chunk → document.summarise → memory.store

The output schema is consumed directly by multiple document namespace tools.
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from nexus.core.config import get_settings
from nexus.core.errors import NetworkError, RateLimitError
from nexus.core.logging import get_logger
from nexus.core.retry import with_retries

log = get_logger(__name__)
settings = get_settings()

_HEADERS = {
    "User-Agent": settings.user_agent,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@with_retries(max_attempts=3)
async def web_fetch(
    url: str,
    max_chars: int = 20_000,
    extract_links: bool = False,
) -> dict[str, Any]:
    """
    Fetch a URL and return cleaned markdown-like text with metadata.
    Output is consumed by document.chunk, document.summarise, etc.
    """
    async with httpx.AsyncClient(
        timeout=20.0,
        follow_redirects=True,
        headers=_HEADERS,
    ) as client:
        resp = await client.get(url)

    if resp.status_code == 429:
        raise RateLimitError(f"Rate limited by {url}", status_code=429, url=url)
    if resp.status_code >= 400:
        raise NetworkError(
            f"HTTP {resp.status_code} fetching {url}",
            status_code=resp.status_code,
            url=url,
        )

    content_type = resp.headers.get("content-type", "").lower()
    if "pdf" in content_type:
        return await fetch_pdf(url)

    html = resp.text
    soup = BeautifulSoup(html, "lxml")

    # Remove boilerplate
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    # Extract metadata
    title = _get_title(soup)
    author = _get_author(soup)
    published_date = _get_date(soup)

    # Get main content
    text = _extract_main_text(soup, max_chars)
    word_count = len(text.split())

    result: dict[str, Any] = {
        "url": str(resp.url),
        "title": title,
        "text": text,
        "author": author,
        "published_date": published_date,
        "word_count": word_count,
        "links": [],
    }

    if extract_links:
        links = []
        for a in soup.find_all("a", href=True)[:50]:
            href = a["href"]
            if href.startswith("http"):
                links.append(href)
            elif href.startswith("/"):
                base = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
                links.append(urljoin(base, href))
        result["links"] = list(set(links))[:30]

    log.debug("web_fetch.complete", url=url[:80], word_count=word_count)
    return result


async def fetch_pdf(url: str, max_pages: int = 30) -> dict[str, Any]:
    """Download and extract text from a PDF."""
    try:
        import io
        import pypdf  # type: ignore

        async with httpx.AsyncClient(timeout=45.0, headers=_HEADERS) as client:
            resp = await client.get(url)

        if resp.status_code >= 400:
            raise NetworkError(f"HTTP {resp.status_code} fetching PDF", status_code=resp.status_code, url=url)

        reader = pypdf.PdfReader(io.BytesIO(resp.content))
        pages = min(len(reader.pages), max_pages)
        text_parts = []
        for i in range(pages):
            page_text = reader.pages[i].extract_text() or ""
            text_parts.append(page_text)

        text = "\n\n".join(text_parts)
        return {
            "url": url,
            "title": reader.metadata.get("/Title", ""),
            "text": text[:50_000],
            "author": reader.metadata.get("/Author", ""),
            "published_date": "",
            "word_count": len(text.split()),
            "links": [],
            "page_count": pages,
        }
    except ImportError:
        log.warning("fetch_pdf.pypdf_not_installed")
        return {
            "url": url, "title": "", "text": "[PDF text extraction requires pypdf]",
            "author": "", "published_date": "", "word_count": 0, "links": [], "page_count": 0,
        }


async def extract_structured(url: str, extraction_hint: str = "") -> dict[str, Any]:
    """Extract tables and structured data from a URL."""
    fetch_result = await web_fetch(url, max_chars=50_000)
    html_resp = await _raw_html(url)
    if not html_resp:
        return {"tables": [], "lists": [], "kv_pairs": {}}

    soup = BeautifulSoup(html_resp, "lxml")
    tables = []
    for table in soup.find_all("table")[:10]:
        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
            if cells:
                rows.append(cells)
        if rows:
            tables.append(rows)

    lists = []
    for ul in soup.find_all(["ul", "ol"])[:10]:
        items = [li.get_text(strip=True) for li in ul.find_all("li")]
        if items:
            lists.append(items)

    return {"tables": tables, "lists": lists, "kv_pairs": {}}


async def resolve_redirects(url: str) -> dict[str, Any]:
    """Follow redirects and return final URL."""
    async with httpx.AsyncClient(
        timeout=10.0, follow_redirects=True, headers=_HEADERS
    ) as client:
        resp = await client.head(url)
    return {"final_url": str(resp.url), "hops": len(resp.history)}


async def check_availability(url: str) -> dict[str, Any]:
    """HEAD request to check if a URL is available."""
    try:
        async with httpx.AsyncClient(
            timeout=8.0, follow_redirects=True, headers=_HEADERS
        ) as client:
            resp = await client.head(url)
        return {"available": resp.status_code < 400, "status_code": resp.status_code}
    except Exception:
        return {"available": False, "status_code": 0}


async def extract_entities(url: str, entity_types: list[str] | None = None) -> dict[str, Any]:
    """Simple entity extraction from fetched text (regex-based; no spacy dependency)."""
    fetch_result = await web_fetch(url)
    text = fetch_result.get("text", "")
    entities: dict[str, list[str]] = {}

    if not entity_types or "MONEY" in entity_types:
        money = re.findall(r"\$[\d,]+(?:\.\d+)?[BMKbmk]?|\₹[\d,]+(?:\.\d+)?[BCLbcl]?", text)
        entities["MONEY"] = list(set(money))[:20]

    if not entity_types or "DATE" in entity_types:
        dates = re.findall(
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b"
            r"|\b\d{4}-\d{2}-\d{2}\b",
            text,
        )
        entities["DATE"] = list(set(dates))[:20]

    if not entity_types or "ORG" in entity_types:
        # Very basic heuristic: capitalised multi-word phrases
        orgs = re.findall(r"\b[A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+){1,3}\b", text)
        entities["ORG"] = list(set(orgs))[:30]

    return {"entities": entities}


async def take_screenshot(url: str, viewport_width: int = 1280) -> dict[str, Any]:
    """Stub: screenshot requires playwright. Returns placeholder artifact."""
    import uuid, os, pathlib
    artifact_id = str(uuid.uuid4())[:8]
    artifact_dir = pathlib.Path(get_settings().artifact_dir)
    artifact_dir.mkdir(exist_ok=True)
    path = str(artifact_dir / f"screenshot_{artifact_id}.txt")
    pathlib.Path(path).write_text(f"[Screenshot stub for {url}]")
    return {"artifact_id": artifact_id, "path": path}


async def crawl_sitemap(domain: str, max_urls: int = 50) -> dict[str, Any]:
    """Fetch and parse sitemap.xml."""
    urls = []
    for sitemap_url in [f"https://{domain}/sitemap.xml", f"https://{domain}/sitemap_index.xml"]:
        try:
            async with httpx.AsyncClient(timeout=15.0, headers=_HEADERS) as client:
                resp = await client.get(sitemap_url)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "lxml")
                urls = [loc.get_text() for loc in soup.find_all("loc")][:max_urls]
                break
        except Exception:
            continue
    return {"urls": urls}


async def fetch_rss(url: str, max_entries: int = 20) -> dict[str, Any]:
    """Fetch and parse an RSS/Atom feed."""
    async with httpx.AsyncClient(timeout=15.0, headers=_HEADERS) as client:
        resp = await client.get(url)
    if resp.status_code >= 400:
        raise NetworkError(f"RSS fetch failed {resp.status_code}", status_code=resp.status_code, url=url)

    soup = BeautifulSoup(resp.text, "lxml")
    entries = []
    for item in soup.find_all(["item", "entry"])[:max_entries]:
        entries.append({
            "title": (item.find("title") or type("", (), {"text": ""})()).text,
            "link": (item.find("link") or type("", (), {"text": ""})()).text,
            "summary": (item.find(["description", "summary"]) or type("", (), {"text": ""})()).text[:500],
            "date": (item.find(["pubdate", "published", "updated"]) or type("", (), {"text": ""})()).text,
        })

    feed_title = ""
    channel = soup.find("channel")
    if channel:
        title_tag = channel.find("title")
        if title_tag:
            feed_title = title_tag.text

    return {"entries": entries, "feed_title": feed_title}


# ── Private helpers ───────────────────────────────────────────────────────────

async def _raw_html(url: str) -> str | None:
    try:
        async with httpx.AsyncClient(timeout=15.0, headers=_HEADERS) as client:
            resp = await client.get(url)
        return resp.text if resp.status_code < 400 else None
    except Exception:
        return None


def _get_title(soup: BeautifulSoup) -> str:
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        return og["content"].strip()
    if soup.title:
        return soup.title.get_text(strip=True)
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else ""


def _get_author(soup: BeautifulSoup) -> str:
    for meta_name in ["author", "article:author"]:
        meta = soup.find("meta", attrs={"name": meta_name})
        if meta and meta.get("content"):
            return meta["content"].strip()
    return ""


def _get_date(soup: BeautifulSoup) -> str:
    for meta_prop in [
        "article:published_time",
        "og:article:published_time",
        "datePublished",
    ]:
        meta = soup.find("meta", property=meta_prop) or soup.find(
            "meta", attrs={"name": meta_prop}
        )
        if meta and meta.get("content"):
            return meta["content"].strip()
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        return time_tag["datetime"].strip()
    return ""


def _extract_main_text(soup: BeautifulSoup, max_chars: int) -> str:
    # Try common content containers
    for selector in ["article", "main", '[role="main"]', ".content", "#content", ".post"]:
        container = soup.select_one(selector)
        if container:
            text = container.get_text(separator="\n", strip=True)
            if len(text) > 200:
                return text[:max_chars]

    # Fallback: body text
    body = soup.find("body")
    if body:
        return body.get_text(separator="\n", strip=True)[:max_chars]

    return soup.get_text(separator="\n", strip=True)[:max_chars]
