"""Remaining analysis tool handlers."""
from __future__ import annotations

import json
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


# ── fact_checker.py ───────────────────────────────────────────────────────────

@with_retries(max_attempts=2)
async def fact_check_claim(
    claim: str,
    search_if_unknown: bool = True,
) -> dict[str, Any]:
    """Verify a claim against stored memories."""
    from nexus.tools.memory.store import get_store
    store = get_store()
    relevant = store.retrieve(claim, max_results=5)
    evidence_text = "\n".join(m.content for m in relevant) if relevant else "No stored evidence."

    prompt = (
        f"Claim to verify: {claim}\n\n"
        f"Available evidence:\n{evidence_text}\n\n"
        "Verdict options: supported, contradicted, unverified, partially_supported\n"
        "Return JSON only:\n"
        '{"verdict": "...", "confidence": 0.8, "evidence": ["..."], "explanation": "..."}'
    )
    result = await _llm_json(prompt)
    return {
        "verdict": result.get("verdict", "unverified"),
        "confidence": result.get("confidence", 0.0),
        "evidence": result.get("evidence", []),
        "explanation": result.get("explanation", result.get("raw", "")),
    }


# ── cross_reference.py ────────────────────────────────────────────────────────

async def cross_reference_finding(
    finding: str,
    cross_reference_type: str = "confirm",
) -> dict[str, Any]:
    from nexus.tools.memory.store import get_store
    store = get_store()
    matches = store.retrieve(finding, max_results=5)
    return {
        "matches": [m.to_dict() for m in matches],
        "confidence": sum(m.confidence for m in matches) / len(matches) if matches else 0.0,
    }


# ── trend.py ─────────────────────────────────────────────────────────────────

async def detect_trend(
    data_points: list[Any],
    time_field: str = "date",
    value_field: str = "value",
    description: str = "",
) -> dict[str, Any]:
    if not data_points:
        return {"trend_direction": "unknown", "trend_strength": 0.0, "key_inflection_points": [], "summary": "No data"}

    try:
        values = [float(d.get(value_field, 0)) for d in data_points if isinstance(d, dict)]
        if len(values) < 2:
            return {"trend_direction": "insufficient_data", "trend_strength": 0.0, "key_inflection_points": [], "summary": ""}
        delta = values[-1] - values[0]
        trend = "up" if delta > 0 else "down" if delta < 0 else "flat"
        strength = abs(delta) / (abs(values[0]) + 1e-9)
        return {
            "trend_direction": trend,
            "trend_strength": round(min(strength, 1.0), 3),
            "key_inflection_points": [],
            "summary": f"Overall {trend} trend ({round(delta, 2)} change over {len(values)} points)",
        }
    except Exception as e:
        return {"trend_direction": "error", "trend_strength": 0.0, "key_inflection_points": [], "summary": str(e)}


# ── competitive.py ────────────────────────────────────────────────────────────

@with_retries(max_attempts=2)
async def build_competitive_map(
    entities: list[Any],
    dimensions: list[str],
) -> dict[str, Any]:
    entities_text = json.dumps(entities[:20], indent=2)
    prompt = (
        f"Build a competitive landscape map.\nDimensions: {', '.join(dimensions)}\n"
        f"Entities:\n{entities_text}\n\n"
        "Return JSON only:\n"
        '{"landscape": {}, "leaders": ["..."], "insights": ["..."]}'
    )
    result = await _llm_json(prompt, max_tokens=2048)
    return {
        "landscape": result.get("landscape", {}),
        "leaders": result.get("leaders", []),
        "insights": result.get("insights", []),
    }


# ── risk.py ───────────────────────────────────────────────────────────────────

@with_retries(max_attempts=2)
async def assess_risks(
    topic: str,
    risk_categories: list[str] | None = None,
) -> dict[str, Any]:
    from nexus.tools.memory.store import get_store
    store = get_store()
    relevant = store.retrieve(topic, max_results=10)
    context = "\n".join(m.content for m in relevant)

    cats = risk_categories or ["regulatory", "market", "operational", "reputational"]
    prompt = (
        f"Topic: {topic}\nRisk categories: {', '.join(cats)}\n\n"
        f"Context:\n{context[:5000]}\n\n"
        "Return JSON only:\n"
        '{"risks": [{"risk": "...", "severity": "high|medium|low", '
        '"likelihood": "high|medium|low", "mitigation": "..."}]}'
    )
    result = await _llm_json(prompt, max_tokens=2048)
    return {"risks": result.get("risks", [])}


# ── bias.py ───────────────────────────────────────────────────────────────────

async def detect_bias(
    findings: list[str],
    sources: list[str] | None = None,
) -> dict[str, Any]:
    unique_domains = set()
    for s in (sources or []):
        try:
            from urllib.parse import urlparse
            unique_domains.add(urlparse(s).netloc)
        except Exception:
            pass
    diversity_score = min(len(unique_domains) / max(len(sources or [1]), 1), 1.0)
    return {
        "bias_indicators": [] if diversity_score > 0.5 else ["Low source diversity"],
        "source_diversity_score": round(diversity_score, 2),
        "recommendations": ["Add sources from alternative perspectives"] if diversity_score < 0.5 else [],
    }
