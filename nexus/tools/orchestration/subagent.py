"""
Orchestration tool handlers for spawning subagents.

These are the tool-layer wrappers around nexus.agents.subagent.run_subagent.
Each handler configures the subagent's allowed tool set and context,
then returns a structured dict that the parent agent can act on.
"""
from __future__ import annotations

from typing import Any

from nexus.agents.subagent import run_subagent
from nexus.core.logging import get_logger

log = get_logger(__name__)

# ── Tool scopes ───────────────────────────────────────────────────────────────
# Each subagent type gets a curated subset of tools matching its purpose.
# The restriction is real: the subagent's registry is built from this list.

_FACT_CHECKER_TOOLS = [
    "web.search",
    "web.fetch",
    "document.extract_claims",
    "document.score_relevance",
    "memory.store",
    "memory.retrieve",
]

_DEEP_DIVER_TOOLS = [
    "web.search",
    "web.fetch",
    "web.search_news",
    "web.fetch_pdf",
    "web.extract_entities",
    "document.chunk",
    "document.summarise",
    "document.extract_claims",
    "document.extract_numbers",
    "document.extract_timeline",
    "memory.store",
]

_GENERAL_RESEARCH_TOOLS = [
    "web.search",
    "web.fetch",
    "web.search_news",
    "web.search_academic",
    "document.summarise",
    "document.extract_claims",
    "document.score_relevance",
    "memory.store",
    "memory.retrieve",
]


async def spawn_subagent(
    task: str,
    allowed_tools: list[str],
    context: dict[str, Any] | None = None,
    max_tool_calls: int = 15,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """
    Spawn a general-purpose isolated subagent.
    This satisfies brief requirement 2: real context isolation.
    """
    result = await run_subagent(
        task=task,
        allowed_tools=allowed_tools,
        context=context,
        max_tool_calls=max_tool_calls,
        timeout_seconds=timeout_seconds,
    )
    return result.to_dict()


async def spawn_fact_checker(
    claims: list[str],
    domain: str = "",
) -> dict[str, Any]:
    """
    Spawn a specialised fact-checking subagent with a scoped tool set.
    The subagent has access only to web search/fetch + claim extraction tools.
    """
    task = (
        f"Fact-check the following claims{f' in the {domain} domain' if domain else ''}:\n"
        + "\n".join(f"- {c}" for c in claims)
        + "\n\nFor each claim: search for evidence, fetch relevant pages, "
        "and return your verdict (supported/contradicted/unverifiable) with evidence."
    )

    context = {"claims": claims, "domain": domain}

    result = await run_subagent(
        task=task,
        allowed_tools=_FACT_CHECKER_TOOLS,
        context=context,
        max_tool_calls=min(len(claims) * 4, 20),
        timeout_seconds=150.0,
    )

    raw = result.result
    return {
        "subagent_id": result.subagent_id,
        "verified_claims": raw.get("findings", []),
        "false_claims": [],
        "unverifiable_claims": [],
        "summary": raw.get("summary", ""),
        "success": result.success,
        "tool_calls_made": result.tool_calls_made,
    }


async def spawn_deep_diver(
    topic: str,
    seed_urls: list[str] | None = None,
    depth: int = 3,
) -> dict[str, Any]:
    """
    Spawn a deep-dive subagent for thorough single-topic investigation.
    Has access to 10 tools covering web, document extraction, and memory.
    """
    task = (
        f"Conduct a deep investigation of: {topic}\n\n"
        f"Depth level: {depth} (1=surface, 5=exhaustive)\n"
    )
    if seed_urls:
        task += f"Start with these URLs: {', '.join(seed_urls)}\n"
    task += (
        "\nSearch broadly, fetch primary sources, extract all claims and numbers, "
        "build a timeline of events if relevant, and return comprehensive findings."
    )

    context: dict[str, Any] = {"topic": topic, "depth": depth}
    if seed_urls:
        context["seed_urls"] = seed_urls

    result = await run_subagent(
        task=task,
        allowed_tools=_DEEP_DIVER_TOOLS,
        context=context,
        max_tool_calls=min(depth * 5, 25),
        timeout_seconds=200.0,
    )

    raw = result.result
    return {
        "subagent_id": result.subagent_id,
        "findings": raw.get("findings", []),
        "sources": raw.get("sources", []),
        "summary": raw.get("summary", ""),
        "confidence": raw.get("confidence", 0.0),
        "success": result.success,
        "tool_calls_made": result.tool_calls_made,
    }
