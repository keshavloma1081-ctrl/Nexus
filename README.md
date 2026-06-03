# NEXUS — Autonomous Deep Research Agent

> Production-shaped autonomous research agent · 60 tools · 6 namespaces · Real subagent isolation · Long-horizon context management

## Architecture

```
User Question
     │
     ▼
Orchestrator (claude-opus-4-5)
  │  Full tool registry (60 tools)
  │  ContextWindow with compaction
  │  ToolExecutor with retries + rate limiting
  │
  ├─► web.*         (search, fetch, news, academic, PDF, entities)
  ├─► document.*    (chunk, summarise, extract, compare, score)
  ├─► memory.*      (store, retrieve, update, graph, export)
  ├─► analysis.*    (synthesise, fact-check, gaps, trends, risk)
  ├─► export.*      (report, JSON, CSV, citations, HTML, brief)
  └─► orchestration.*
        └─► spawn_subagent ──► SubAgent (claude-sonnet-4-5)
                                 Isolated context
                                 Scoped tool set
                                 Structured SubagentResult
                                      │
                                      ▼
                              merge_results → synthesise → write_report
```

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Add ANTHROPIC_API_KEY (required)
# Add BRAVE_API_KEY or SERPER_API_KEY for real web search

# Run research
nexus research "What is the state of UPI payments in India in 2024?"

# List tools
nexus tools

# Start API server
nexus serve
```

## Five Brief Requirements — Where They Live

| Requirement | Implementation |
|---|---|
| 50+ tools, 4+ namespaces | `nexus/core/registry.py` — 60 tools, 6 namespaces, model-driven selection |
| Subagent orchestration | `nexus/agents/subagent.py` — fresh API session, isolated context, scoped tools |
| Long-horizon context | `nexus/core/context.py` — ContextWindow with explicit compaction strategy |
| Production scaffolding | `nexus/core/{logging,retry,rate_limiter,errors,executor}.py` |
| Composable I/O | `web.search → web.fetch → document.chunk → document.summarise → memory.store → analysis.synthesise → export.write_report` |

## Running Tests

```bash
pytest tests/ -v
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check + tool count |
| GET | `/tools` | List all tools (filter by `?namespace=web`) |
| POST | `/research` | Start async research session |
| POST | `/research/sync` | Synchronous research |
| GET | `/research/{id}` | Poll session status |
| GET | `/rate-limits` | Current rate limiter utilisation |
| GET | `/registry/summary` | Tool registry summary |

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ | Anthropic API key |
| `BRAVE_API_KEY` | recommended | Brave Search API key |
| `SERPER_API_KEY` | fallback | Serper (Google wrapper) key |
| `ORCHESTRATOR_MODEL` | optional | Default: `claude-opus-4-5` |
| `SUBAGENT_MODEL` | optional | Default: `claude-sonnet-4-5` |
| `ANTHROPIC_RPM` | optional | Rate limit (default: 50 req/min) |
| `LOG_LEVEL` | optional | DEBUG/INFO/WARNING/ERROR |

## Project Structure

```
nexus/
├── nexus/
│   ├── agents/          # Orchestrator + subagent runner
│   ├── api/             # FastAPI application
│   ├── core/            # Config, context, errors, executor, rate limiter, registry, retry
│   └── tools/
│       ├── web/         # search, fetch, academic
│       ├── document/    # chunk, summarise, extract, sentiment, compare
│       ├── memory/      # store, graph
│       ├── analysis/    # synthesiser, fact_checker, planner
│       ├── export/      # writer, citations, renderer
│       └── orchestration/ # subagent, planner, session
├── tests/
│   ├── unit/            # Core component unit tests
│   └── integration/     # Tool pipeline integration tests
├── evals/               # Evaluation harness
├── MEMO.md              # Build memo (brief requirement)
└── pyproject.toml
```
