"""Document summariser: calls Anthropic to produce structured summaries."""
from __future__ import annotations

import json
from typing import Any

import anthropic

from nexus.core.config import get_settings
from nexus.core.logging import get_logger
from nexus.core.retry import with_retries

log = get_logger(__name__)
settings = get_settings()

_LENGTH_PROMPTS = {
    "one_sentence": "Summarise in exactly one sentence.",
    "one_paragraph": "Summarise in one paragraph (3-5 sentences).",
    "bullet_points": "Summarise as 5-8 bullet points. Each bullet on a new line starting with '•'.",
    "detailed": "Provide a detailed summary covering all major points, preserving key data and statistics.",
}


@with_retries(max_attempts=3)
async def summarise_document(
    text: str,
    target_length: str = "bullet_points",
    focus: str = "",
    source_url: str = "",
) -> dict[str, Any]:
    """
    Summarise document text. Consumes text output from web.fetch or document.chunk.
    Returns structured output consumed by analysis.synthesise and memory.store.
    """
    if not text.strip():
        return {"summary": "", "key_points": [], "word_count": 0, "source_url": source_url}

    length_instruction = _LENGTH_PROMPTS.get(target_length, _LENGTH_PROMPTS["bullet_points"])
    focus_instruction = f"\nFocus specifically on: {focus}" if focus else ""

    prompt = (
        f"{length_instruction}{focus_instruction}\n\n"
        "Return JSON only:\n"
        '{"summary": "...", "key_points": ["...", "..."]}\n\n'
        f"Text to summarise:\n{text[:15000]}"
    )

    client = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value()
    )
    response = await client.messages.create(
        model=settings.subagent_model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text.strip()
    try:
        clean = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean)
    except (json.JSONDecodeError, IndexError):
        parsed = {"summary": raw, "key_points": []}

    summary = parsed.get("summary", "")
    return {
        "summary": summary,
        "key_points": parsed.get("key_points", []),
        "word_count": len(summary.split()),
        "source_url": source_url,
    }
