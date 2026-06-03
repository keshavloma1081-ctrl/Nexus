"""
Tool executor: the single dispatch point for all tool calls.

Every tool call flows through execute(). This gives us:
  - Uniform observability (structured logs)
  - Rate-limit acquisition before the call
  - Timeout enforcement via asyncio.wait_for
  - Input schema validation (violations logged; session continues)
  - Typed error wrapping (raw exceptions → NexusError subclasses)
  - Call accounting (feeds into context manager + session status)
"""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from nexus.core.errors import (
    NexusError,
    ToolError,
    ToolTimeoutError,
    MaxToolCallsExceeded,
)
from nexus.core.logging import bind_tool, get_logger
from nexus.core.rate_limiter import get_limiter
from nexus.core.registry import ToolRegistry, ToolSpec

log = get_logger(__name__)


def _validate_against_schema(
    data: dict[str, Any], schema: dict[str, Any], label: str
) -> list[str]:
    """
    Validate data against a JSON Schema dict.
    Returns a list of violation strings (empty = valid).
    Uses jsonschema if available; falls back to required-fields-only check.
    """
    violations: list[str] = []
    try:
        import jsonschema  # type: ignore
        try:
            jsonschema.validate(data, schema)
        except jsonschema.ValidationError as exc:
            violations.append(f"{label}: {exc.message}")
        except jsonschema.SchemaError as exc:
            violations.append(f"{label} schema error: {exc.message}")
    except ImportError:
        # jsonschema not installed — fall back to required-fields check only
        required = schema.get("required", [])
        for field in required:
            if field not in data:
                violations.append(f"{label}: required field '{field}' missing")
    return violations


class ExecutorStats:
    """Lightweight counters; one instance per session."""

    def __init__(self) -> None:
        self.total_calls: int = 0
        self.failed_calls: int = 0
        self.schema_violations: int = 0
        self.tool_call_counts: dict[str, int] = {}

    def record(self, tool_name: str, *, success: bool) -> None:
        self.total_calls += 1
        if not success:
            self.failed_calls += 1
        self.tool_call_counts[tool_name] = (
            self.tool_call_counts.get(tool_name, 0) + 1
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "failed_calls": self.failed_calls,
            "schema_violations": self.schema_violations,
            "success_rate": (
                round((self.total_calls - self.failed_calls) / self.total_calls, 3)
                if self.total_calls
                else 1.0
            ),
            "top_tools": sorted(
                self.tool_call_counts.items(), key=lambda x: -x[1]
            )[:10],
        }


class ToolExecutor:
    """
    Stateful executor bound to one session.

    Parameters
    ----------
    registry:        ToolRegistry with all tools
    max_tool_calls:  hard ceiling; raises MaxToolCallsExceeded if hit
    stats:           optional pre-existing stats object (useful for subagents)
    validate_inputs: if True, validate tool inputs against input_schema
    """

    def __init__(
        self,
        registry: ToolRegistry,
        max_tool_calls: int = 150,
        stats: ExecutorStats | None = None,
        validate_inputs: bool = True,
    ) -> None:
        self._registry = registry
        self._max_tool_calls = max_tool_calls
        self.stats: ExecutorStats = stats or ExecutorStats()
        self._validate_inputs = validate_inputs
        self._session_start = time.monotonic()

    async def execute(self, tool_name: str, tool_input: dict[str, Any]) -> Any:
        """
        Execute a tool by name with the given input dict.
        Returns the tool output on success.
        Raises NexusError subclasses on failure.
        """
        if self.stats.total_calls >= self._max_tool_calls:
            raise MaxToolCallsExceeded(
                f"Session hit the hard ceiling of {self._max_tool_calls} tool calls",
                context={"tool_attempted": tool_name},
            )

        call_id = str(uuid.uuid4())[:8]
        bind_tool(tool_name)

        log.info(
            "tool.execute.start",
            call_id=call_id,
            tool=tool_name,
            call_number=self.stats.total_calls + 1,
        )

        spec: ToolSpec = self._registry.get(tool_name)
        t0 = time.monotonic()

        # ── Input schema validation ────────────────────────────────────────────
        if self._validate_inputs and spec.input_schema:
            violations = _validate_against_schema(
                tool_input, spec.input_schema, label=f"{tool_name}.input"
            )
            if violations:
                self.stats.schema_violations += 1
                for v in violations:
                    log.warning(
                        "tool.schema_violation",
                        violation=v,
                        tool=tool_name,
                        call_id=call_id,
                    )
                # Log but don't abort — a schema mismatch should not crash a
                # long-running session; the model should receive the error via
                # tool_result is_error=True from the orchestrator.

        try:
            # ── Rate limiting ──────────────────────────────────────────────────
            if spec.rate_limiter:
                limiter = get_limiter(spec.rate_limiter)
                await limiter.acquire()

            # ── Execute with timeout ───────────────────────────────────────────
            result = await asyncio.wait_for(
                spec.call(**tool_input),
                timeout=spec.timeout_seconds,
            )

            elapsed = time.monotonic() - t0
            self.stats.record(tool_name, success=True)

            log.info(
                "tool.execute.success",
                call_id=call_id,
                tool=tool_name,
                elapsed_s=round(elapsed, 3),
            )

            return result

        except asyncio.TimeoutError:
            elapsed = time.monotonic() - t0
            self.stats.record(tool_name, success=False)
            log.error(
                "tool.execute.timeout",
                call_id=call_id,
                tool=tool_name,
                timeout_s=spec.timeout_seconds,
            )
            raise ToolTimeoutError(
                f"Tool {tool_name!r} timed out after {spec.timeout_seconds}s",
                context={"call_id": call_id, "elapsed_s": elapsed},
            )

        except NexusError:
            self.stats.record(tool_name, success=False)
            raise

        except Exception as exc:
            elapsed = time.monotonic() - t0
            self.stats.record(tool_name, success=False)
            log.exception(
                "tool.execute.unexpected_error",
                call_id=call_id,
                tool=tool_name,
                error=str(exc),
            )
            raise ToolError(
                f"Tool {tool_name!r} raised unexpected error: {exc}",
                context={"call_id": call_id, "original_error": str(exc)},
            ) from exc

        finally:
            bind_tool(None)

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._session_start

    def snapshot(self) -> dict[str, Any]:
        return {
            "elapsed_s": round(self.elapsed_seconds(), 1),
            "max_tool_calls": self._max_tool_calls,
            **self.stats.snapshot(),
        }
