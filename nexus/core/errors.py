"""
NEXUS typed error hierarchy.

Every error the agent can raise is a subclass of NexusError.
Tool authors raise specific subclasses; the orchestrator catches
NexusError and decides whether to retry, skip, or abort.
"""
from __future__ import annotations

from typing import Any


class NexusError(Exception):
    """Base for all NEXUS errors. Always carries a machine-readable code."""

    code: str = "nexus.error"
    retryable: bool = False

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.context: dict[str, Any] = context or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "message": str(self),
            "retryable": self.retryable,
            "context": self.context,
        }


# ── Tool errors ───────────────────────────────────────────────────────────────

class ToolError(NexusError):
    """Generic tool execution failure."""
    code = "tool.error"


class ToolNotFoundError(ToolError):
    """The model requested a tool that doesn't exist in the registry."""
    code = "tool.not_found"
    retryable = False


class ToolInputError(ToolError):
    """Tool received invalid or missing input."""
    code = "tool.input_invalid"
    retryable = False


class ToolOutputError(ToolError):
    """Tool produced output that failed schema validation."""
    code = "tool.output_invalid"
    retryable = False


class ToolTimeoutError(ToolError):
    """Tool execution exceeded its allowed duration."""
    code = "tool.timeout"
    retryable = True


# ── Network / external service errors ────────────────────────────────────────

class NetworkError(NexusError):
    """External HTTP call failed."""
    code = "network.error"
    retryable = True

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        if status_code is not None:
            ctx["status_code"] = status_code
        if url is not None:
            ctx["url"] = url
        super().__init__(message, context=ctx)
        self.status_code = status_code


class RateLimitError(NetworkError):
    """Upstream API returned 429."""
    code = "network.rate_limit"
    retryable = True


class AuthError(NetworkError):
    """Upstream API returned 401/403."""
    code = "network.auth"
    retryable = False


# ── Context management errors ─────────────────────────────────────────────────

class ContextBudgetExceeded(NexusError):
    """Session has exceeded the configured token budget."""
    code = "context.budget_exceeded"
    retryable = False


class SessionExpired(NexusError):
    """Session has been closed or timed out."""
    code = "session.expired"
    retryable = False


# ── Subagent errors ───────────────────────────────────────────────────────────

class SubagentError(NexusError):
    """A spawned subagent returned an error result."""
    code = "subagent.error"
    retryable = True


class SubagentTimeoutError(SubagentError):
    """Subagent did not complete within the allowed wall-clock budget."""
    code = "subagent.timeout"
    retryable = False


# ── Orchestration errors ──────────────────────────────────────────────────────

class PlanError(NexusError):
    """The orchestrator failed to produce or parse a research plan."""
    code = "orchestration.plan_error"
    retryable = True


class MaxToolCallsExceeded(NexusError):
    """Session hit the hard ceiling on tool calls."""
    code = "orchestration.max_tool_calls"
    retryable = False
