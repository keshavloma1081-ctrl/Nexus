"""FastAPI app: REST interface to the NEXUS orchestrator."""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nexus.core.config import get_settings
from nexus.core.logging import configure_logging, get_logger
from nexus.core.rate_limiter import bootstrap_limiters, all_utilisation
from nexus.core.registry import get_registry

log = get_logger(__name__)
settings = get_settings()

# ── Active sessions store ─────────────────────────────────────────────────────
_sessions: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(level=settings.log_level, json=False)
    bootstrap_limiters(
        anthropic_rpm=settings.anthropic_rpm,
        search_rpm=settings.search_rpm,
        scrape_rps=settings.scrape_rps,
    )
    reg = get_registry()
    log.info("app.startup", tools=len(reg), namespaces=list(reg.by_namespace().keys()))
    yield
    log.info("app.shutdown")


app = FastAPI(
    title="NEXUS Research Agent",
    description="Autonomous deep-research agent with 50+ tools across 6 namespaces",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request/response models ───────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=10, description="Research question")
    max_tool_calls: int = Field(default=50, ge=5, le=150)
    token_budget: int = Field(default=100_000, ge=10_000, le=200_000)


class ResearchResponse(BaseModel):
    session_id: str
    status: str
    message: str


class SessionStatus(BaseModel):
    session_id: str
    status: str
    tool_call_count: int = 0
    elapsed_seconds: float = 0.0
    artifact_paths: list[str] = []
    error: str | None = None
    result: dict[str, Any] | None = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    reg = get_registry()
    return {
        "status": "ok",
        "tools": len(reg),
        "namespaces": list(reg.by_namespace().keys()),
        "active_sessions": len(_sessions),
    }


@app.get("/tools")
async def list_tools(namespace: str | None = None):
    reg = get_registry()
    if namespace:
        ns_map = reg.by_namespace()
        if namespace not in ns_map:
            raise HTTPException(status_code=404, detail=f"Namespace {namespace!r} not found")
        tools = ns_map[namespace]
    else:
        tools = reg.all_specs()

    return {
        "tools": [
            {
                "name": t.name,
                "namespace": t.namespace,
                "description": t.description[:200],
                "rate_limiter": t.rate_limiter,
                "timeout_seconds": t.timeout_seconds,
            }
            for t in tools
        ],
        "total": len(tools),
    }


@app.post("/research", response_model=ResearchResponse)
async def start_research(req: ResearchRequest, background_tasks: BackgroundTasks):
    """Start an async research session. Poll /research/{session_id} for status."""
    from nexus.agents.orchestrator import Orchestrator
    from nexus.tools.memory.store import reset_store

    reset_store()
    orch = Orchestrator()
    session_id = f"api-{int(time.time())}"
    _sessions[session_id] = {"status": "running", "started_at": time.time()}

    async def _run():
        try:
            result = await orch.run(
                req.question,
                max_tool_calls=req.max_tool_calls,
                token_budget=req.token_budget,
            )
            _sessions[session_id] = {
                "status": "complete" if result.success else "failed",
                "result": {
                    "session_id": result.session_id,
                    "tool_call_count": result.tool_call_count,
                    "elapsed_seconds": result.elapsed_seconds,
                    "artifact_paths": result.artifact_paths,
                    "final_synthesis": result.final_synthesis,
                    "error": result.error,
                    "stats": result.stats,
                },
                "started_at": _sessions[session_id]["started_at"],
            }
        except Exception as exc:
            _sessions[session_id] = {
                "status": "failed",
                "error": str(exc),
                "started_at": _sessions[session_id]["started_at"],
            }

    background_tasks.add_task(_run)
    return ResearchResponse(
        session_id=session_id,
        status="running",
        message="Research session started. Poll /research/{session_id} for updates.",
    )


@app.post("/research/sync")
async def research_sync(req: ResearchRequest):
    """Synchronous research (waits for completion). Use for short sessions only."""
    from nexus.agents.orchestrator import Orchestrator
    from nexus.tools.memory.store import reset_store

    reset_store()
    orch = Orchestrator()
    result = await orch.run(
        req.question,
        max_tool_calls=req.max_tool_calls,
        token_budget=req.token_budget,
    )
    return {
        "session_id": result.session_id,
        "success": result.success,
        "tool_call_count": result.tool_call_count,
        "elapsed_seconds": result.elapsed_seconds,
        "artifact_paths": result.artifact_paths,
        "final_synthesis": result.final_synthesis,
        "error": result.error,
        "stats": result.stats,
    }


@app.get("/research/{session_id}", response_model=SessionStatus)
async def get_session(session_id: str):
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    sess = _sessions[session_id]
    elapsed = time.time() - sess.get("started_at", time.time())
    result = sess.get("result", {})
    return SessionStatus(
        session_id=session_id,
        status=sess["status"],
        tool_call_count=result.get("tool_call_count", 0),
        elapsed_seconds=round(elapsed, 1),
        artifact_paths=result.get("artifact_paths", []),
        error=sess.get("error"),
        result=result if sess["status"] == "complete" else None,
    )


@app.get("/rate-limits")
async def rate_limits():
    return all_utilisation()


@app.get("/registry/summary")
async def registry_summary():
    reg = get_registry()
    return reg.summary()
