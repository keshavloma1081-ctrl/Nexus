"""Document tools: sentiment, compare, scorer, translate."""
from __future__ import annotations

import json
from typing import Any

import anthropic

from nexus.core.config import get_settings
from nexus.core.retry import with_retries

settings = get_settings()


def _client():
    return anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())


async def _llm_json(prompt: str, max_tokens: int = 1024) -> Any:
    r = await _client().messages.create(
        model=settings.subagent_model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = r.content[0].text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except Exception:
        return {"raw": raw}


@with_retries(max_attempts=2)
async def detect_sentiment(text: str, granularity: str = "document") -> dict[str, Any]:
    result = await _llm_json(
        f"Analyse sentiment at {granularity} level. Return JSON only:\n"
        '{"overall_sentiment":"positive|negative|neutral","sentiment_score":0.0,"tone_labels":[]}\n\n'
        f"Text:\n{text[:8000]}"
    )
    return {
        "overall_sentiment": result.get("overall_sentiment", "neutral"),
        "sentiment_score": result.get("sentiment_score", 0.0),
        "tone_labels": result.get("tone_labels", []),
    }


@with_retries(max_attempts=2)
async def compare_documents(
    text_a: str, text_b: str,
    comparison_dimensions: list[str] | None = None,
    source_url_a: str = "", source_url_b: str = "",
) -> dict[str, Any]:
    dims = comparison_dimensions or ["factual_claims", "tone", "data_points"]
    result = await _llm_json(
        f"Compare two documents on dimensions: {', '.join(dims)}.\n"
        "Return JSON only:\n"
        '{"agreements":[],"contradictions":[],"unique_to_a":[],"unique_to_b":[]}\n\n'
        f"Document A:\n{text_a[:5000]}\n\nDocument B:\n{text_b[:5000]}"
    )
    return {
        "agreements": result.get("agreements", []),
        "contradictions": result.get("contradictions", []),
        "unique_to_a": result.get("unique_to_a", []),
        "unique_to_b": result.get("unique_to_b", []),
    }


@with_retries(max_attempts=2)
async def score_relevance(text: str, research_question: str) -> dict[str, Any]:
    result = await _llm_json(
        f"Research question: {research_question}\n\n"
        "Score relevance 0.0-1.0. Return JSON only:\n"
        '{"relevance_score":0.0,"reasoning":"..."}\n\n'
        f"Text:\n{text[:6000]}"
    )
    return {
        "relevance_score": result.get("relevance_score", 0.5),
        "reasoning": result.get("reasoning", result.get("raw", "")),
    }


async def translate_document(text: str, source_language: str = "auto") -> dict[str, Any]:
    result = await _llm_json(
        f"Translate this text to English (source: {source_language}). "
        "Return JSON only:\n"
        '{"translated_text":"...","detected_language":"..."}\n\n'
        f"Text:\n{text[:10000]}"
    )
    return {
        "translated_text": result.get("translated_text", text),
        "detected_language": result.get("detected_language", source_language),
    }
