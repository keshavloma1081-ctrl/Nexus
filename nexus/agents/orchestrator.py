"""
NEXUS root orchestrator — with session tracing wired in.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import anthropic

from nexus.core.config import get_settings
from nexus.core.context import ContextWindow
from nexus.core.errors import (
    ContextBudgetExceeded,
    MaxToolCallsExceeded,
    NexusError,
)
from nexus.core.executor import ToolExecutor
from nexus.core.logging import bind_agent, bind_session, get_logger
from nexus.core.rate_limiter import bootstrap_limiters
from nexus.core.registry import get_registry
from nexus.core.tracer import SessionTracer

log = get_logger(__name__)
settings = get_settings()


_SYSTEM_PROMPT = """\
You are NEXUS, an expert autonomous research agent. You have access to {tool_count} tools \
across {namespace_count} namespaces: web (search and fetch), document (analysis), \
memory (persistent findings), analysis (synthesis and reasoning), export (artifacts), \
and orchestration (subagents and planning).

Your goal is to answer research questions with depth, accuracy, and proper citation.

Research methodology:
1. Decompose the question (orchestration.decompose_question)
2. Plan your approach (orchestration.plan_research)
3. Execute: search → fetch → extract → store findings in memory
4. For complex sub-topics, spawn focused subagents (orchestration.spawn_subagent)
5. Periodically check progress (orchestration.session_status)
6. Cross-reference findings (analysis.cross_reference, analysis.fact_check)
7. Synthesise (analysis.synthesise)
8. Export the final report (export.write_report, export.generate_citations)

Key principles:
- Store every significant finding in memory immediately after discovering it
- Use subagents for parallel investigation of independent sub-questions
- Cite sources explicitly; never assert facts without a source URL
- If a source is paywalled or unavailable, note it and find an alternative
- Use orchestration.checkpoint after major milestones
- If stuck, use orchestration.request_human_input

Context management: you are operating within a {token_budget:,}-token budget. \
The context manager will compact old messages automatically. \
Critical: always store findings in memory BEFORE the conversation is compacted.

Current session: {session_id}
"""


@dataclass
class SessionResult:
    session_id: str
    research_question: str
    success: bool
    artifact_paths: list[str] = field(default_factory=list)
    final_synthesis: str = ""
    error: str | None = None
    tool_call_count: int = 0
    context_compactions: int = 0
    elapsed_seconds: float = 0.0
    subagent_results: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    trace_path: str | None = None


class Orchestrator:
    def __init__(self) -> None:
        bootstrap_limiters(
            anthropic_rpm=settings.anthropic_rpm,
            search_rpm=settings.search_rpm,
            scrape_rps=settings.scrape_rps,
        )
        self._registry = get_registry()
        log.info(
            "orchestrator.init",
            tool_count=len(self._registry),
            namespaces=list(self._registry.by_namespace().keys()),
        )

    async def run(
        self,
        research_question: str,
        *,
        max_tool_calls: int | None = None,
        token_budget: int | None = None,
    ) -> SessionResult:
        session_id = f"sess-{str(uuid.uuid4())[:8]}"
        bind_session(session_id)
        bind_agent("orchestrator")

        _max_calls = max_tool_calls or settings.max_tool_calls_per_session
        _budget = token_budget or settings.context_token_budget

        tracer = SessionTracer(session_id=session_id)
        tracer.record_session_start(
            question=research_question,
            model=settings.orchestrator_model,
            tool_count=len(self._registry),
        )

        log.info(
            "session.start",
            session_id=session_id,
            question=research_question[:200],
            max_tool_calls=_max_calls,
            token_budget=_budget,
        )

        executor = ToolExecutor(registry=self._registry, max_tool_calls=_max_calls)
        ctx_window = ContextWindow(budget=_budget)
        client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value()
        )

        ns = self._registry.by_namespace()
        system = _SYSTEM_PROMPT.format(
            tool_count=len(self._registry),
            namespace_count=len(ns),
            token_budget=_budget,
            session_id=session_id,
        )

        initial_msg = {
            "role": "user",
            "content": (
                f"Research question: {research_question}\n\n"
                "Please begin your research now. Start by decomposing the question "
                "and creating a research plan."
            ),
        }
        ctx_window.append(initial_msg)

        t0 = time.monotonic()
        artifact_paths: list[str] = []
        subagent_results: list[dict[str, Any]] = []
        final_synthesis = ""
        session_error: str | None = None

        try:
            while True:
                tracer.record_llm_request(
                    message_count=len(ctx_window.messages()),
                    token_estimate=ctx_window.token_count,
                )

                response = await client.messages.create(
                    model=settings.orchestrator_model,
                    max_tokens=settings.max_tokens,
                    system=system,
                    tools=self._registry.anthropic_tools(),
                    messages=ctx_window.messages(),
                )

                tool_use_blocks = [b for b in response.content if hasattr(b, "type") and b.type == "tool_use"]
                tracer.record_llm_response(
                    stop_reason=response.stop_reason,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    tool_calls_in_response=len(tool_use_blocks),
                )

                log.info(
                    "orchestrator.llm_response",
                    stop_reason=response.stop_reason,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    tool_calls_so_far=executor.stats.total_calls,
                )

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": response.content,
                }
                ctx_window.append(assistant_msg)

                if response.stop_reason == "end_turn":
                    for block in response.content:
                        if hasattr(block, "text") and block.text.strip():
                            final_synthesis = block.text.strip()
                    log.info("session.end_turn", session_id=session_id)
                    break

                if response.stop_reason == "tool_use":
                    tool_results = []
                    for block in response.content:
                        if not hasattr(block, "type") or block.type != "tool_use":
                            continue

                        tool_name: str = block.name
                        tool_input: dict[str, Any] = (
                            block.input if isinstance(block.input, dict) else {}
                        )

                        tracer.record_tool_call(
                            tool_name=tool_name,
                            tool_input=tool_input,
                            call_number=executor.stats.total_calls + 1,
                        )

                        log.info(
                            "orchestrator.tool_dispatch",
                            tool=tool_name,
                            call_number=executor.stats.total_calls + 1,
                        )

                        t_tool = time.monotonic()
                        try:
                            tool_output = await executor.execute(tool_name, tool_input)
                            elapsed_tool = time.monotonic() - t_tool

                            tracer.record_tool_result(
                                tool_name=tool_name,
                                result=tool_output,
                                elapsed_s=elapsed_tool,
                            )

                            if isinstance(tool_output, dict):
                                if "path" in tool_output:
                                    artifact_paths.append(tool_output["path"])
                                if tool_name.startswith("orchestration.spawn"):
                                    subagent_results.append(tool_output)
                                    if "subagent_id" in tool_output:
                                        tracer.record_subagent_end(
                                            subagent_id=tool_output["subagent_id"],
                                            success=tool_output.get("success", False),
                                            tool_calls_made=tool_output.get("tool_calls_made", 0),
                                            elapsed_s=tool_output.get("elapsed_seconds", 0),
                                        )

                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": json.dumps(tool_output, default=str),
                            })

                        except MaxToolCallsExceeded as exc:
                            tracer.record_tool_error(
                                tool_name=tool_name,
                                error_code=exc.code,
                                message=str(exc),
                                retryable=exc.retryable,
                            )
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "is_error": True,
                                "content": json.dumps({"error": str(exc)}),
                            })
                            ctx_window.append({"role": "user", "content": tool_results})
                            raise

                        except NexusError as exc:
                            tracer.record_tool_error(
                                tool_name=tool_name,
                                error_code=exc.code,
                                message=str(exc),
                                retryable=exc.retryable,
                            )
                            log.warning(
                                "orchestrator.tool_error",
                                tool=tool_name,
                                error_code=exc.code,
                                retryable=exc.retryable,
                            )
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "is_error": True,
                                "content": json.dumps(exc.to_dict()),
                            })

                    ctx_window.append({"role": "user", "content": tool_results})
                    continue

                log.warning("orchestrator.unexpected_stop", stop_reason=response.stop_reason)
                break

        except MaxToolCallsExceeded as exc:
            session_error = str(exc)
            log.warning("session.terminated.max_calls", error=str(exc))

        except ContextBudgetExceeded as exc:
            session_error = str(exc)
            log.error("session.terminated.context_budget", error=str(exc))

        except Exception as exc:
            session_error = str(exc)
            log.exception("session.terminated.unexpected", error=str(exc))

        elapsed = time.monotonic() - t0

        tracer.record_session_end(
            success=session_error is None,
            total_tool_calls=executor.stats.total_calls,
            context_compactions=ctx_window.compaction_count,
            artifact_paths=list(set(artifact_paths)),
            error=session_error,
        )
        trace_path = str(tracer.close())

        result = SessionResult(
            session_id=session_id,
            research_question=research_question,
            success=session_error is None,
            artifact_paths=list(set(artifact_paths)),
            final_synthesis=final_synthesis,
            error=session_error,
            tool_call_count=executor.stats.total_calls,
            context_compactions=ctx_window.compaction_count,
            elapsed_seconds=round(elapsed, 2),
            subagent_results=subagent_results,
            stats=executor.snapshot(),
            trace_path=trace_path,
        )

        log.info(
            "session.complete",
            session_id=session_id,
            success=result.success,
            tool_calls=result.tool_call_count,
            elapsed_s=result.elapsed_seconds,
            artifacts=len(result.artifact_paths),
            trace=trace_path,
        )

        return result
