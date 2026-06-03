"""Export tools: report writer, CSV, JSON, citations, HTML renderer, executive brief."""
from __future__ import annotations

import csv
import io
import json
import pathlib
import time
import uuid
from typing import Any

import anthropic

from nexus.core.config import get_settings
from nexus.core.logging import get_logger
from nexus.core.retry import with_retries

log = get_logger(__name__)
settings = get_settings()


def _artifact_dir() -> pathlib.Path:
    d = pathlib.Path(settings.artifact_dir)
    d.mkdir(exist_ok=True)
    return d


def _new_id() -> str:
    return str(uuid.uuid4())[:8]


async def write_report(
    title: str,
    synthesis: str,
    research_question: str,
    sections: list[Any] | None = None,
    citations: list[str] | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    """Write a markdown research report to disk."""
    artifact_id = _new_id()
    fname = filename or f"report_{artifact_id}.md"
    path = _artifact_dir() / fname

    lines = [
        f"# {title}",
        "",
        f"**Research Question:** {research_question}",
        "",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}*",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
        synthesis,
        "",
    ]

    if sections:
        for sec in sections:
            if isinstance(sec, dict):
                lines.append(f"## {sec.get('title', 'Section')}")
                lines.append("")
                lines.append(sec.get("description", ""))
                for kp in sec.get("key_points", []):
                    lines.append(f"- {kp}")
                lines.append("")

    if citations:
        lines.append("## References")
        lines.append("")
        for i, cite in enumerate(citations, 1):
            lines.append(f"{i}. {cite}")

    content = "\n".join(lines)
    path.write_text(content, encoding="utf-8")

    log.info("export.report_written", path=str(path), word_count=len(content.split()))
    return {
        "artifact_id": artifact_id,
        "path": str(path),
        "word_count": len(content.split()),
    }


async def write_json(data: dict[str, Any], filename: str | None = None) -> dict[str, Any]:
    artifact_id = _new_id()
    fname = filename or f"data_{artifact_id}.json"
    path = _artifact_dir() / fname
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return {"artifact_id": artifact_id, "path": str(path)}


async def write_csv(
    rows: list[dict[str, Any]],
    filename: str | None = None,
    headers: list[str] | None = None,
) -> dict[str, Any]:
    if not rows:
        return {"artifact_id": "", "path": "", "row_count": 0}

    artifact_id = _new_id()
    fname = filename or f"data_{artifact_id}.csv"
    path = _artifact_dir() / fname

    fieldnames = headers or list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8")

    return {"artifact_id": artifact_id, "path": str(path), "row_count": len(rows)}


async def build_executive_brief(
    report_path: str,
    max_words: int = 500,
) -> dict[str, Any]:
    """Condense a full report into an executive brief using LLM."""
    try:
        content = pathlib.Path(report_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"brief": "Report not found.", "artifact_id": ""}

    client = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value()
    )
    response = await client.messages.create(
        model=settings.subagent_model,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Condense this research report into an executive brief of max {max_words} words. "
                "Use clear sections: Key Findings, Implications, Recommendations.\n\n"
                f"Report:\n{content[:8000]}"
            ),
        }],
    )
    brief = response.content[0].text.strip()
    artifact_id = _new_id()
    path = _artifact_dir() / f"brief_{artifact_id}.md"
    path.write_text(brief, encoding="utf-8")

    return {"brief": brief, "artifact_id": artifact_id}


async def create_source_index() -> dict[str, Any]:
    from nexus.tools.memory.store import get_store
    store = get_store()
    sources = store.list_all(memory_type="source")
    index = [
        {
            "url": m.source_url,
            "title": m.content[:100],
            "confidence": m.confidence,
            "stored_at": m.stored_at,
        }
        for m in sources
    ]
    artifact_id = _new_id()
    path = _artifact_dir() / f"source_index_{artifact_id}.json"
    path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return {"index": index, "artifact_id": artifact_id}


async def draft_email(
    report_path: str,
    recipient: str = "",
    context: str = "",
) -> dict[str, Any]:
    try:
        content = pathlib.Path(report_path).read_text(encoding="utf-8")[:3000]
    except FileNotFoundError:
        content = ""

    client = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value()
    )
    response = await client.messages.create(
        model=settings.subagent_model,
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": (
                f"Write a professional email summarising this research report.\n"
                f"Recipient: {recipient or 'Stakeholder'}\n"
                f"Context: {context}\n\n"
                "Return JSON only:\n"
                '{"subject": "...", "body": "..."}\n\n'
                f"Report excerpt:\n{content}"
            ),
        }],
    )
    raw = response.content[0].text.strip().replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"subject": "Research Report", "body": raw}

    return {"subject": parsed.get("subject", ""), "body": parsed.get("body", "")}
