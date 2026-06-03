"""Document extraction tools: claims, timeline, numbers, follow-up questions."""
from __future__ import annotations

import json
import re
from typing import Any

import anthropic

from nexus.core.config import get_settings
from nexus.core.logging import get_logger
from nexus.core.retry import with_retries

log = get_logger(__name__)
settings = get_settings()


def _client() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value()
    )


async def _llm_json(prompt: str, max_tokens: int = 1024) -> Any:
    """Call the subagent model and parse JSON response."""
    response = await _client().messages.create(
        model=settings.subagent_model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    clean = raw.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"raw": raw}


@with_retries(max_attempts=2)
async def extract_claims(
    text: str,
    claim_types: list[str] | None = None,
) -> dict[str, Any]:
    """Extract factual claims with confidence scores."""
    types_hint = f" Focus on claim types: {', '.join(claim_types)}." if claim_types else ""
    prompt = (
        f"Extract factual claims from the text.{types_hint}\n"
        "Return JSON only:\n"
        '{"claims": [{"claim": "...", "confidence": 0.9, "quote": "...", "claim_type": "..."}]}\n\n'
        f"Text:\n{text[:12000]}"
    )
    result = await _llm_json(prompt, max_tokens=2048)
    return {"claims": result.get("claims", [])}


@with_retries(max_attempts=2)
async def extract_timeline(
    text: str,
    entity_filter: str = "",
) -> dict[str, Any]:
    """Extract chronological timeline of events."""
    entity_hint = f" Focus on events involving: {entity_filter}." if entity_filter else ""
    prompt = (
        f"Extract a chronological timeline of events from this text.{entity_hint}\n"
        "Return JSON only:\n"
        '{"events": [{"date": "YYYY-MM or YYYY", "event": "...", "source_quote": "..."}]}\n\n'
        f"Text:\n{text[:12000]}"
    )
    result = await _llm_json(prompt, max_tokens=2048)
    return {"events": result.get("events", [])}


@with_retries(max_attempts=2)
async def extract_numbers(
    text: str,
    number_types: list[str] | None = None,
) -> dict[str, Any]:
    """Extract numerical data points with context."""
    # Fast path: regex extraction before LLM
    money_pattern = r"(?:USD|INR|EUR|GBP|\$|₹|€|£)\s*[\d,]+(?:\.\d+)?(?:\s*(?:billion|million|trillion|crore|lakh|thousand|B|M|T|K))?"
    pct_pattern = r"\d+(?:\.\d+)?\s*%"

    numbers = []
    for match in re.finditer(money_pattern, text):
        numbers.append({
            "value": match.group(),
            "unit": "currency",
            "context": text[max(0, match.start()-50):match.end()+50].strip(),
            "number_type": "currency",
        })
    for match in re.finditer(pct_pattern, text):
        numbers.append({
            "value": match.group(),
            "unit": "percent",
            "context": text[max(0, match.start()-50):match.end()+50].strip(),
            "number_type": "percentage",
        })

    return {"numbers": numbers[:50]}


@with_retries(max_attempts=2)
async def generate_questions(
    text: str,
    research_question: str,
    num_questions: int = 5,
) -> dict[str, Any]:
    """Generate follow-up research questions from document content."""
    prompt = (
        f"Original research question: {research_question}\n\n"
        f"After reading this document, generate {num_questions} follow-up research questions "
        "that would deepen the investigation.\n"
        "Return JSON only:\n"
        '{"questions": ["?", "?", ...]}\n\n'
        f"Document:\n{text[:8000]}"
    )
    result = await _llm_json(prompt)
    return {"questions": result.get("questions", [])}
