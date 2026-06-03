"""Orchestration session tools: status, checkpoint, human input."""
from __future__ import annotations

import json
import pathlib
import time
import uuid
from typing import Any

from nexus.core.logging import get_logger

log = get_logger(__name__)

# Session start time (module-level; reset when store resets)
_SESSION_START = time.time()
_SESSION_TOOL_CALLS = 0


def _reset_session() -> None:
    global _SESSION_START, _SESSION_TOOL_CALLS
    _SESSION_START = time.time()
    _SESSION_TOOL_CALLS = 0


async def get_session_status() -> dict[str, Any]:
    """Return current session stats."""
    from nexus.tools.memory.store import get_store
    store = get_store()
    elapsed = time.time() - _SESSION_START
    return {
        "tool_calls_made": _SESSION_TOOL_CALLS,
        "tool_calls_remaining": 150 - _SESSION_TOOL_CALLS,
        "context_utilisation": 0.0,  # filled by executor
        "elapsed_seconds": round(elapsed, 1),
        "memories_stored": len(store),
    }


async def save_checkpoint(
    checkpoint_name: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Persist a checkpoint of current session state."""
    from nexus.tools.memory.store import get_store
    store = get_store()

    checkpoint_id = str(uuid.uuid4())[:8]
    name = checkpoint_name or f"checkpoint_{checkpoint_id}"
    checkpoint_dir = pathlib.Path(".nexus_sessions")
    checkpoint_dir.mkdir(exist_ok=True)
    path = checkpoint_dir / f"{name}.json"

    data = {
        "checkpoint_id": checkpoint_id,
        "name": name,
        "notes": notes,
        "timestamp": time.time(),
        "memories": store.export(),
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("checkpoint.saved", checkpoint_id=checkpoint_id, path=str(path))
    return {"checkpoint_id": checkpoint_id, "path": str(path)}


async def request_human_input(
    question: str,
    options: list[str] | None = None,
    context: str = "",
) -> dict[str, Any]:
    """
    Request input from the human operator.
    In CLI mode: blocks on stdin. In API mode: returns a prompt for the caller.
    """
    import sys
    if sys.stdin.isatty():
        print(f"\n{'='*60}")
        print(f"NEXUS AGENT REQUIRES INPUT")
        print(f"{'='*60}")
        if context:
            print(f"Context: {context}")
        print(f"\nQuestion: {question}")
        if options:
            for i, opt in enumerate(options, 1):
                print(f"  {i}. {opt}")
        response = input("\nYour response: ").strip()
        option_chosen = ""
        if options:
            try:
                idx = int(response) - 1
                option_chosen = options[idx] if 0 <= idx < len(options) else response
            except ValueError:
                option_chosen = response
        return {"response": response, "option_chosen": option_chosen}
    else:
        # Non-interactive: return placeholder
        return {
            "response": options[0] if options else "continue",
            "option_chosen": options[0] if options else "",
        }
