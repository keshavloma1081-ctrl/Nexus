# CLAUDE.md — NEXUS Agent Project Conventions

This file documents how to work with NEXUS using Claude or any AI coding assistant.
It serves as the agent's own system-level context for the codebase.

---

## Project structure

```
nexus/
  core/          # Infrastructure: config, context, errors, executor, rate_limiter, registry, retry, tracer
  agents/        # Orchestrator, subagent runner, parallel executor
  tools/         # All 61 tool handlers organised by namespace
    web/         # HTTP tools: search, fetch, PDF, academic
    document/    # NLP tools: chunk, summarise, extract, compare
    memory/      # Session memory: store, retrieve, graph
    analysis/    # Reasoning: synthesise, fact-check, trend, risk
    export/      # Output: report, CSV, JSON, citations, HTML
    orchestration/ # Control: subagent spawning, planning, session
  api/           # FastAPI REST interface
tests/
  unit/          # Fast, no-network tests
  integration/   # End-to-end pipeline tests (mocked and real)
evals/           # Eval harness with 5 fixed research questions
scripts/         # smoke_test.py
docs/            # VIDEO_SCRIPT.md
```

---

## Core design invariants

**Never add routing logic to the orchestrator.**
The orchestrator passes the full tool list to every Anthropic API call.
The model selects tools. If you're tempted to add `if intent == X: call tool Y`,
stop. Add a better tool description instead.

**Every tool must return a dict matching its `output_schema`.**
The executor validates inputs against `input_schema`. Output validation
is the handler's responsibility. Mismatched outputs break downstream composability.

**Subagents cannot spawn subagents.**
`_FACT_CHECKER_TOOLS`, `_DEEP_DIVER_TOOLS`, and `_GENERAL_RESEARCH_TOOLS`
must never include `orchestration.spawn_subagent` or `orchestration.spawn_parallel`.
Enforce this in tests.

**Rate limiters are mandatory for external calls.**
Every tool that calls an external API must set `rate_limiter` in its ToolSpec.
Valid values: `"anthropic"`, `"search"`, `"scrape"`.

**Context compaction is the safety net; memory.store is the real solution.**
Remind the model in the system prompt to store findings immediately.
Compaction only saves what was already in the conversation.

---

## Adding a new tool

1. Add a `ToolSpec` dict to `_TOOL_DEFINITIONS` in `nexus/core/registry.py`.
2. Create the handler function in the appropriate `nexus/tools/<namespace>/` module.
3. Add at least one test in `tests/unit/` or `tests/integration/`.
4. Verify: `ANTHROPIC_API_KEY=sk-ant-stub python -m pytest tests/ -q --no-cov`

Naming convention: `namespace.verb_noun` (e.g. `web.fetch_pdf`, `memory.store`).

---

## Adding a new namespace

1. Create `nexus/tools/<namespace>/` with `__init__.py`.
2. Register tools in `registry.py` under the new namespace string.
3. Update `CLAUDE.md` and `MEMO.md` namespace lists.
4. Add namespace to the CI registry audit job in `.github/workflows/ci.yml`.

---

## Running tests

```bash
make test           # All 141 tests
make test-unit      # Unit only (fast)
make test-integ     # Integration only
make smoke          # End-to-end mock session (no API key needed)
make eval-dry       # Eval harness validation
```

Coverage threshold: 70%. Run with `--cov` to see the report.

---

## Session traces

Every orchestrator run writes a JSONL trace to `.nexus_sessions/<session_id>.jsonl`.
Each line is a JSON event with `event_type`, `session_id`, `timestamp`, and flat payload fields.

To summarise a trace:
```python
from nexus.core.tracer import summarise_trace
print(summarise_trace(".nexus_sessions/sess-abc123.jsonl"))
```

The trace file is the primary submission artifact.

---

## Environment variables

| Variable | Required | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ | — |
| `BRAVE_API_KEY` | recommended | — |
| `SERPER_API_KEY` | fallback | — |
| `ORCHESTRATOR_MODEL` | optional | `claude-opus-4-5` |
| `SUBAGENT_MODEL` | optional | `claude-sonnet-4-5` |
| `ANTHROPIC_RPM` | optional | `50` |
| `LOG_LEVEL` | optional | `INFO` |

Copy `.env.example` to `.env` and fill in your keys.

---

## Known limitations (see MEMO.md for full list)

- Memory store uses bag-of-words similarity (not embeddings)
- `web.screenshot` returns a stub (no Playwright)
- Rate limiter is in-process (not Redis-backed)
- OTel span export is configured but not wired up
- Parallel subagent prompt guidance is not in the system prompt yet
