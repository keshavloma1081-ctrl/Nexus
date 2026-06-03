"""
Subagent runner: NEXUS's implementation of requirement 2.

A subagent is a fully independent Anthropic API session:
  - Fresh context window (no parent conversation history)
  - Scoped tool set (only the tools passed in allowed_tools)
  - Its own ToolExecutor and ContextWindow instances
  - Structured return value (SubagentResult) that the parent can consume

What makes this a REAL subagent (not a function relabelled):
  - The subagent calls the Anthropic API independently
  - It has a separate token budget and tool-call ceiling
  - It cannot read or write the parent's memory store directly
  - All communication is through the structured SubagentResult
  - The parent passes context as a plain data dict, not as messages
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import anthropic

from nexus.core.config import get_settings
from nexus.core.context import ContextWindow
from nexus.core.errors import SubagentError, SubagentTimeoutError
from nexus.core.executor import ToolExecutor, ExecutorStats
from nexus.core.logging import bind_agent, get_logger
from nexus.core.registry import get_registry

log = get_logger(__name__)
settings = get_settings()


@dataclass
class SubagentResult:
    """Structured return value from a completed subagent run."""

    subagent_id: str
    task: str
    success: bool
    result: dict[str, Any]
    tool_calls_made: int
    elapsed_seconds: float
    error: str | None = None
    token_usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subagent_id": self.subagent_id,
            "task": self.task,
            "success": self.success,
            "result": self.result,
            "tool_calls_made": self.tool_calls_made,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "error": self.error,
            "token_usage": self.token_usage,
        }


_SUBAGENT_SYSTEM = """\
You are a focused research subagent. You have been given a specific task and a \
limited set of tools. Complete the task, use your tools efficiently, and return \
a JSON object as your final message in this exact format:

{
  "findings": ["<finding 1>", "<finding 2>", ...],
  "sources": ["<url 1>", "<url 2>", ...],
  "summary": "<one paragraph summary>",
  "confidence": <0.0-1.0>,
  "metadata": {}
}

Do not include any text outside this JSON object in your final message.
Constraints:
- You cannot spawn further subagents.
- Complete your task with the tools available; do not ask for additional tools.
- Be concise. Prioritise quality of findings over quantity.
"""


async def run_subagent(
    task: str,
    allowed_tools: list[str],
    context: dict[str, Any] | None = None,
    max_tool_calls: int = 15,
    timeout_seconds: float = 120.0,
) -> SubagentResult:
    """
    Execute a subagent in an isolated context.

    Parameters
    ----------
    task:            Natural language task description
    allowed_tools:   Subset of tool names the subagent may use
    context:         Structured data injected into the first user message
    max_tool_calls:  Hard ceiling on tool calls for this subagent
    timeout_seconds: Wall-clock timeout for the entire subagent run
    """
    subagent_id = f"sa-{str(uuid.uuid4())[:8]}"
    bind_agent(subagent_id)
    t0 = time.monotonic()

    log.info(
        "subagent.start",
        subagent_id=subagent_id,
        task=task[:120],
        allowed_tools=allowed_tools,
        max_tool_calls=max_tool_calls,
    )

    try:
        result = await asyncio.wait_for(
            _run_subagent_inner(
                subagent_id=subagent_id,
                task=task,
                allowed_tools=allowed_tools,
                context=context or {},
                max_tool_calls=max_tool_calls,
            ),
            timeout=timeout_seconds,
        )
        result.elapsed_seconds = time.monotonic() - t0
        log.info(
            "subagent.complete",
            subagent_id=subagent_id,
            success=result.success,
            tool_calls=result.tool_calls_made,
            elapsed_s=round(result.elapsed_seconds, 2),
        )
        return result

    except asyncio.TimeoutError:
        elapsed = time.monotonic() - t0
        log.error(
            "subagent.timeout",
            subagent_id=subagent_id,
            timeout_s=timeout_seconds,
        )
        raise SubagentTimeoutError(
            f"Subagent {subagent_id} timed out after {timeout_seconds}s",
            context={"task": task, "elapsed_s": elapsed},
        )


async def _run_subagent_inner(
    subagent_id: str,
    task: str,
    allowed_tools: list[str],
    context: dict[str, Any],
    max_tool_calls: int,
) -> SubagentResult:
    """Core subagent agentic loop (no timeout wrapper here)."""
    registry = get_registry()

    # Validate allowed_tools against registry
    valid_tools = [t for t in allowed_tools if t in registry]
    if len(valid_tools) < len(allowed_tools):
        missing = set(allowed_tools) - set(valid_tools)
        log.warning("subagent.unknown_tools", missing=list(missing))

    # Build scoped Anthropic tools list
    anthropic_tools = [
        registry.get(t).to_anthropic_spec() for t in valid_tools
    ]

    # Subagent has its own executor and context window
    executor = ToolExecutor(
        registry=registry,
        max_tool_calls=max_tool_calls,
        stats=ExecutorStats(),
    )
    ctx_window = ContextWindow(
        budget=min(40_000, settings.context_token_budget // 4),
        tail_messages=4,
    )

    client = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value()
    )

    # Build initial user message
    context_block = (
        f"\n\nContext provided by parent agent:\n{json.dumps(context, indent=2)}"
        if context
        else ""
    )
    initial_message = {
        "role": "user",
        "content": f"Task: {task}{context_block}",
    }
    ctx_window.append(initial_message)

    total_input_tokens = 0
    total_output_tokens = 0

    # Agentic loop
    while True:
        response = await client.messages.create(
            model=settings.subagent_model,
            max_tokens=settings.max_tokens,
            system=_SUBAGENT_SYSTEM,
            tools=anthropic_tools,
            messages=ctx_window.messages(),
        )

        total_input_tokens += response.usage.input_tokens
        total_output_tokens += response.usage.output_tokens

        # Append assistant response
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": response.content,
        }
        ctx_window.append(assistant_msg)

        # Check stop reason
        if response.stop_reason == "end_turn":
            # Extract the JSON result from the last text block
            result_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    result_text = block.text.strip()

            parsed_result: dict[str, Any] = {}
            try:
                # Strip any markdown fences
                clean = result_text
                if clean.startswith("```"):
                    clean = "\n".join(clean.split("\n")[1:])
                if clean.endswith("```"):
                    clean = "\n".join(clean.split("\n")[:-1])
                parsed_result = json.loads(clean.strip())
            except (json.JSONDecodeError, ValueError) as exc:
                log.warning(
                    "subagent.result_parse_error",
                    subagent_id=subagent_id,
                    error=str(exc),
                    raw=result_text[:200],
                )
                parsed_result = {"raw_text": result_text, "parse_error": str(exc)}

            return SubagentResult(
                subagent_id=subagent_id,
                task=task,
                success=True,
                result=parsed_result,
                tool_calls_made=executor.stats.total_calls,
                elapsed_seconds=0.0,  # filled by caller
                token_usage={
                    "input": total_input_tokens,
                    "output": total_output_tokens,
                },
            )

        # Process tool use blocks
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                try:
                    tool_output = await executor.execute(
                        block.name,
                        block.input if isinstance(block.input, dict) else {},
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(tool_output, default=str),
                    })
                except Exception as exc:
                    log.warning(
                        "subagent.tool_error",
                        subagent_id=subagent_id,
                        tool=block.name,
                        error=str(exc),
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "is_error": True,
                        "content": json.dumps({"error": str(exc)}),
                    })

            tool_results_msg = {"role": "user", "content": tool_results}
            ctx_window.append(tool_results_msg)
            continue

        # Unexpected stop reason
        log.warning(
            "subagent.unexpected_stop_reason",
            stop_reason=response.stop_reason,
            subagent_id=subagent_id,
        )
        break

    return SubagentResult(
        subagent_id=subagent_id,
        task=task,
        success=False,
        result={},
        tool_calls_made=executor.stats.total_calls,
        elapsed_seconds=0.0,
        error="Subagent loop exited without producing a result",
    )
