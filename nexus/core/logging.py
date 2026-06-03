"""
Structured logging for NEXUS.

All log calls go through structlog. JSON renderer in production;
pretty ConsoleRenderer in development. Bound context (session_id,
agent_id, tool_name) flows automatically via contextvars.
"""
from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from typing import Any

import structlog
from structlog.types import EventDict, WrappedLogger

# ── Context vars (propagated across async boundaries) ─────────────────────────
_session_id: ContextVar[str | None] = ContextVar("session_id", default=None)
_agent_id: ContextVar[str | None] = ContextVar("agent_id", default=None)
_tool_name: ContextVar[str | None] = ContextVar("tool_name", default=None)


def bind_session(session_id: str) -> None:
    _session_id.set(session_id)


def bind_agent(agent_id: str) -> None:
    _agent_id.set(agent_id)


def bind_tool(tool_name: str | None) -> None:
    _tool_name.set(tool_name)


# ── Processors ────────────────────────────────────────────────────────────────

def _inject_context(
    logger: WrappedLogger, method: str, event_dict: EventDict
) -> EventDict:
    """Inject context-var values into every log record."""
    if sid := _session_id.get():
        event_dict["session_id"] = sid
    if aid := _agent_id.get():
        event_dict["agent_id"] = aid
    if tn := _tool_name.get():
        event_dict["tool_name"] = tn
    return event_dict


# ── Setup ─────────────────────────────────────────────────────────────────────

def configure_logging(level: str = "INFO", *, json: bool = False) -> None:
    """Call once at process start. Idempotent."""
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        _inject_context,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]

    if json:
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Silence noisy libraries
    for noisy in ("httpx", "httpcore", "anthropic", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str = "nexus") -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
