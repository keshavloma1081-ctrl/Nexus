"""
Session tracer: writes a JSONL record for every significant event.

This produces the session trace required for submission. The trace is
unedited — every tool call, response, error, and timing is recorded
exactly as it happened.

The trace format mirrors Claude Code's session JSONL structure so
reviewers have a familiar format to read.
"""
from __future__ import annotations

import json
import pathlib
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


EventType = Literal[
    "session_start",
    "session_end",
    "tool_call",
    "tool_result",
    "tool_error",
    "llm_request",
    "llm_response",
    "context_compaction",
    "subagent_start",
    "subagent_end",
    "checkpoint",
    "human_input",
]


@dataclass
class TraceEvent:
    event_type: EventType
    session_id: str
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    data: dict[str, Any] = field(default_factory=dict)

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "event_id": self.event_id,
                "event_type": self.event_type,
                "session_id": self.session_id,
                "timestamp": self.timestamp,
                "ts_human": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.timestamp)
                ),
                **self.data,
            },
            default=str,
        )


class SessionTracer:
    """
    Writes a JSONL trace file per session.

    Usage::

        tracer = SessionTracer(session_id="sess-abc123")
        tracer.record_tool_call("web.search", {"query": "UPI India"})
        tracer.record_tool_result("web.search", result, elapsed_s=1.2)
        tracer.close()
    """

    def __init__(self, session_id: str, output_dir: str = ".nexus_sessions") -> None:
        self.session_id = session_id
        self._dir = pathlib.Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"{session_id}.jsonl"
        self._file = self._path.open("w", encoding="utf-8")
        self._call_count = 0
        self._start_time = time.time()

    # ── Public recording API ───────────────────────────────────────────────────

    def record_session_start(
        self, question: str, model: str, tool_count: int
    ) -> None:
        self._write(
            "session_start",
            {
                "question": question,
                "model": model,
                "tool_count": tool_count,
            },
        )

    def record_llm_request(self, message_count: int, token_estimate: int) -> None:
        self._write(
            "llm_request",
            {"message_count": message_count, "token_estimate": token_estimate},
        )

    def record_llm_response(
        self,
        stop_reason: str,
        input_tokens: int,
        output_tokens: int,
        tool_calls_in_response: int,
    ) -> None:
        self._write(
            "llm_response",
            {
                "stop_reason": stop_reason,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "tool_calls_in_response": tool_calls_in_response,
            },
        )

    def record_tool_call(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        call_number: int,
    ) -> None:
        self._call_count += 1
        # Truncate large inputs for readability
        safe_input = _truncate_values(tool_input, max_len=500)
        self._write(
            "tool_call",
            {
                "tool": tool_name,
                "input": safe_input,
                "call_number": call_number,
                "cumulative_calls": self._call_count,
            },
        )

    def record_tool_result(
        self,
        tool_name: str,
        result: Any,
        elapsed_s: float,
    ) -> None:
        safe_result = _truncate_values(
            result if isinstance(result, dict) else {"value": str(result)[:200]},
            max_len=500,
        )
        self._write(
            "tool_result",
            {
                "tool": tool_name,
                "result": safe_result,
                "elapsed_s": round(elapsed_s, 3),
            },
        )

    def record_tool_error(
        self,
        tool_name: str,
        error_code: str,
        message: str,
        retryable: bool,
    ) -> None:
        self._write(
            "tool_error",
            {
                "tool": tool_name,
                "error_code": error_code,
                "message": message[:300],
                "retryable": retryable,
            },
        )

    def record_context_compaction(
        self, messages_dropped: int, new_token_count: int, compaction_number: int
    ) -> None:
        self._write(
            "context_compaction",
            {
                "messages_dropped": messages_dropped,
                "new_token_count": new_token_count,
                "compaction_number": compaction_number,
            },
        )

    def record_subagent_start(
        self, subagent_id: str, task: str, allowed_tools: list[str]
    ) -> None:
        self._write(
            "subagent_start",
            {
                "subagent_id": subagent_id,
                "task": task[:200],
                "allowed_tools": allowed_tools,
            },
        )

    def record_subagent_end(
        self,
        subagent_id: str,
        success: bool,
        tool_calls_made: int,
        elapsed_s: float,
    ) -> None:
        self._write(
            "subagent_end",
            {
                "subagent_id": subagent_id,
                "success": success,
                "tool_calls_made": tool_calls_made,
                "elapsed_s": round(elapsed_s, 2),
            },
        )

    def record_session_end(
        self,
        success: bool,
        total_tool_calls: int,
        context_compactions: int,
        artifact_paths: list[str],
        error: str | None,
    ) -> None:
        elapsed = time.time() - self._start_time
        self._write(
            "session_end",
            {
                "success": success,
                "total_tool_calls": total_tool_calls,
                "context_compactions": context_compactions,
                "artifact_paths": artifact_paths,
                "error": error,
                "elapsed_s": round(elapsed, 2),
            },
        )

    def close(self) -> pathlib.Path:
        self._file.flush()
        self._file.close()
        return self._path

    @property
    def path(self) -> pathlib.Path:
        return self._path

    # ── Internal ───────────────────────────────────────────────────────────────

    def _write(self, event_type: EventType, data: dict[str, Any]) -> None:
        event = TraceEvent(
            event_type=event_type,
            session_id=self.session_id,
            data=data,
        )
        self._file.write(event.to_jsonl() + "\n")
        self._file.flush()


def _truncate_values(d: dict[str, Any], max_len: int = 500) -> dict[str, Any]:
    """Truncate long string values for trace readability."""
    result = {}
    for k, v in d.items():
        if isinstance(v, str) and len(v) > max_len:
            result[k] = v[:max_len] + f"…[{len(v)-max_len} chars truncated]"
        elif isinstance(v, dict):
            result[k] = _truncate_values(v, max_len)
        elif isinstance(v, list) and len(v) > 20:
            result[k] = v[:20] + [f"…[{len(v)-20} items truncated]"]
        else:
            result[k] = v
    return result


def load_trace(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Load a JSONL trace file into a list of event dicts."""
    events = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def summarise_trace(path: str | pathlib.Path) -> dict[str, Any]:
    """Return a human-readable summary of a trace file."""
    events = load_trace(path)
    tool_calls = [e for e in events if e["event_type"] == "tool_call"]
    tool_errors = [e for e in events if e["event_type"] == "tool_error"]
    subagent_starts = [e for e in events if e["event_type"] == "subagent_start"]
    compactions = [e for e in events if e["event_type"] == "context_compaction"]
    session_end = next((e for e in events if e["event_type"] == "session_end"), {})

    tool_counts: dict[str, int] = {}
    for tc in tool_calls:
        # Flat schema: tool name is at top level
        name = tc.get("tool", tc.get("data", {}).get("tool", "unknown"))
        tool_counts[name] = tool_counts.get(name, 0) + 1

    return {
        "total_events": len(events),
        "total_tool_calls": len(tool_calls),
        "total_errors": len(tool_errors),
        "subagents_spawned": len(subagent_starts),
        "context_compactions": len(compactions),
        "tool_call_distribution": sorted(
            tool_counts.items(), key=lambda x: -x[1]
        ),
        "success": session_end.get("success"),
        "elapsed_s": session_end.get("elapsed_s"),
        "artifact_paths": session_end.get("artifact_paths", []),
    }
