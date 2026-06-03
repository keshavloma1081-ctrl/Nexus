"""Analysis tools: synthesiser, planner, gap analysis, completeness scoring."""
from __future__ import annotations

import json
import uuid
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


async def _llm_json(prompt: str, max_tokens: int = 2048) -> Any:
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


# ── synthesiser.py ────────────────────────────────────────────────────────────

@with_retries(max_attempts=2)
async def synthesise_findings(
    findings: list[str],
    research_question: str,
    synthesis_style: str = "structured",
) -> dict[str, Any]:
    """
    Synthesise multiple findings into a coherent response.
    Consumes output from memory.retrieve or direct finding strings.
    """
    findings_text = "\n".join(f"- {f}" for f in findings)
    style_map = {
        "narrative": "as a flowing narrative essay",
        "structured": "as structured sections with headers",
        "executive_summary": "as a concise executive summary (max 300 words)",
    }
    style_desc = style_map.get(synthesis_style, style_map["structured"])

    prompt = (
        f"Research question: {research_question}\n\n"
        f"Synthesise these findings {style_desc}. Identify evidence gaps.\n"
        "Return JSON only:\n"
        '{"synthesis": "...", "confidence_level": "high|medium|low", '
        '"evidence_gaps": ["...", ...]}\n\n'
        f"Findings:\n{findings_text[:10000]}"
    )
    result = await _llm_json(prompt, max_tokens=4096)
    return {
        "synthesis": result.get("synthesis", result.get("raw", "")),
        "confidence_level": result.get("confidence_level", "medium"),
        "evidence_gaps": result.get("evidence_gaps", []),
    }


# ── planner.py ────────────────────────────────────────────────────────────────

@with_retries(max_attempts=2)
async def identify_gaps(
    research_question: str,
    covered_topics: list[str] | None = None,
) -> dict[str, Any]:
    """Identify gaps in research coverage."""
    covered = "\n".join(f"- {t}" for t in (covered_topics or []))
    prompt = (
        f"Research question: {research_question}\n\n"
        f"Already covered:\n{covered or 'Nothing yet'}\n\n"
        "What important aspects are still missing? Return JSON only:\n"
        '{"gaps": ["...", ...], "priority_gaps": ["...", ...]}'
    )
    result = await _llm_json(prompt)
    return {
        "gaps": result.get("gaps", []),
        "priority_gaps": result.get("priority_gaps", []),
    }


@with_retries(max_attempts=2)
async def generate_outline(
    research_question: str,
    report_type: str = "analytical",
) -> dict[str, Any]:
    """Generate a report outline from accumulated research."""
    from nexus.tools.memory.store import get_store
    store = get_store()
    all_mems = store.list_all()
    findings_sample = "\n".join(m.content[:100] for m in all_mems[:20])

    prompt = (
        f"Research question: {research_question}\nReport type: {report_type}\n\n"
        f"Current findings sample:\n{findings_sample}\n\n"
        "Generate a report outline. Return JSON only:\n"
        '{"sections": [{"title": "...", "description": "...", "key_points": ["..."]}], '
        '"estimated_length": "X pages"}'
    )
    result = await _llm_json(prompt)
    return {
        "sections": result.get("sections", []),
        "estimated_length": result.get("estimated_length", "5-8 pages"),
    }


@with_retries(max_attempts=2)
async def score_completeness(
    research_question: str,
    sub_questions_answered: list[str] | None = None,
    sub_questions_unanswered: list[str] | None = None,
) -> dict[str, Any]:
    """Score research completeness 0-100."""
    answered = sub_questions_answered or []
    unanswered = sub_questions_unanswered or []
    total = len(answered) + len(unanswered)
    if total == 0:
        score = 0
    else:
        score = int((len(answered) / total) * 100)
    return {
        "completeness_score": score,
        "explanation": f"{len(answered)} of {total} sub-questions answered.",
        "next_steps": [f"Answer: {q}" for q in unanswered[:5]],
    }


@with_retries(max_attempts=2)
async def decompose_question(
    research_question: str,
    depth: str = "medium",
    domain_hints: list[str] | None = None,
) -> dict[str, Any]:
    """Break a complex question into prioritised sub-questions."""
    n_questions = {"shallow": 3, "medium": 6, "deep": 10}.get(depth, 6)
    domain = f" Domain context: {', '.join(domain_hints)}." if domain_hints else ""
    prompt = (
        f"Research question: {research_question}{domain}\n\n"
        f"Decompose into {n_questions} specific sub-questions, ordered by priority.\n"
        "Return JSON only:\n"
        '{"sub_questions": [{"question": "...", "priority": 1, "reasoning": "..."}], '
        '"research_plan": "..."}'
    )
    result = await _llm_json(prompt, max_tokens=2048)
    return {
        "sub_questions": result.get("sub_questions", []),
        "research_plan": result.get("research_plan", ""),
    }


@with_retries(max_attempts=2)
async def plan_research(
    research_question: str,
    available_tools: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a detailed research plan with tool sequence."""
    plan_id = str(uuid.uuid4())[:8]
    tools_hint = (
        f"Available tools: {', '.join(available_tools[:15])}" if available_tools else ""
    )
    prompt = (
        f"Research question: {research_question}\n{tools_hint}\n\n"
        "Create a step-by-step research plan. Return JSON only:\n"
        '{"plan_id": "' + plan_id + '", '
        '"steps": [{"step": 1, "action": "...", "tool": "...", "expected_output": "..."}], '
        '"estimated_tool_calls": 25}'
    )
    result = await _llm_json(prompt, max_tokens=2048)
    result["plan_id"] = plan_id
    return result


async def evaluate_plan(
    plan_id: str,
    completed_steps: list[Any] | None = None,
    current_findings: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate plan progress."""
    completed = len(completed_steps or [])
    return {
        "on_track": True,
        "progress_pct": min(completed * 10, 90),
        "recommended_adjustments": [],
    }


async def merge_results(
    subagent_results: list[Any],
    dedup_strategy: str = "semantic",
) -> dict[str, Any]:
    """Merge multiple subagent results into unified findings."""
    all_findings = []
    all_sources = []
    source_map: dict[str, list[int]] = {}

    for i, r in enumerate(subagent_results):
        result_data = r.get("result", r) if isinstance(r, dict) else {}
        findings = result_data.get("findings", [])
        sources = result_data.get("sources", [])
        all_findings.extend(findings)
        all_sources.extend(sources)
        for s in sources:
            source_map.setdefault(s, []).append(i)

    # Simple dedup: exact match
    seen = set()
    deduped = []
    for f in all_findings:
        key = f.strip().lower()[:100]
        if key not in seen:
            seen.add(key)
            deduped.append(f)

    return {
        "merged_findings": deduped,
        "conflicts": [],
        "source_map": source_map,
    }
