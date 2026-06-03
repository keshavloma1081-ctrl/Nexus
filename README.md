# NEXUS — Autonomous Deep Research Agent

> **61 tools · 6 namespaces · Real subagent isolation · Parallel execution · Long-horizon context management**

NEXUS takes a research question, decomposes it into sub-questions, dispatches parallel subagents for independent investigation, accumulates findings in a session memory store, and delivers a cited, structured markdown report.

---

## Quick Start

```bash
# Install
pip install anthropic fastapi "uvicorn[standard]" pydantic pydantic-settings \
    httpx tenacity structlog numpy rich typer beautifulsoup4 lxml

# Configure
cp .env.example .env
# Add ANTHROPIC_API_KEY (required)
# Add BRAVE_API_KEY or SERPER_API_KEY for real web search

# Run research
nexus research "What is the current state of UPI payments in India?"

# List all 61 tools
nexus tools

# Start REST API
nexus serve
```

---

## Example Output

```
Question: What is the current state of UPI payments in India?

Session: sess-a4f2c8b1 · 24 tool calls · 2 subagents · 47s
```

```
 1  🤖 orchestration.decompose_question
 2  🤖 orchestration.plan_research
 3  🌐 web.search → query="UPI India 2024 transactions volume"
 4  🌐 web.search → query="PhonePe Google Pay market share UPI"
 5  🌐 web.fetch → url="https://npci.org/upi-stats"
 6  📄 document.extract_numbers → text="16.58 billion transactions..."
 7  🧠 memory.store → content="UPI: 16.58B tx in Oct 2024"
 8  🌐 web.fetch → url="https://rbi.gov.in/payments-report"
 9  🧠 memory.store → content="RBI MDR cap 1.1% for PPI-funded..."
10  🤖 orchestration.spawn_parallel → 2 sub-questions in parallel
11  🔬 analysis.fact_check → claim="PhonePe holds 48% UPI share"
12  🔬 analysis.cross_reference → finding="Paytm decline post-RBI action"
13  🧠 memory.retrieve → query="UPI regulatory market India"
14  🔬 analysis.synthesise → style="structured"
15  📤 export.generate_citations → 5 sources
16  📤 export.write_report → "UPI Payments India 2024.md"
17  🔬 analysis.score_completeness → score=82/100
```

**Report excerpt** (see `examples/upi_india_2024.md` for full output):

```markdown
## Executive Summary

India's UPI processed 16.58 billion transactions worth ₹23.5 lakh crore in
October 2024, representing 46% year-on-year growth. PhonePe holds 48% market
share, Google Pay 37%, Paytm 8%. RBI's January 2024 interchange framework
introduced the first revenue model for UPI intermediaries...
```

**Inspect the trace:**

```bash
python scripts/inspect_trace.py                    # latest session
python scripts/inspect_trace.py --all             # list all sessions
python scripts/inspect_trace.py sess-abc.jsonl -f # full event dump
```

---

## Architecture

```
Research Question
       │
       ▼
  Orchestrator  (claude-opus · full 61-tool registry · no routing logic)
       │
       ├─▶ web.*       search, fetch, news, academic, PDF, RSS
       ├─▶ document.*  chunk, summarise, extract claims/numbers/timeline
       ├─▶ memory.*    store, retrieve, knowledge graph, hypothesis
       ├─▶ analysis.*  synthesise, fact-check, trend, competitive map
       ├─▶ export.*    report, CSV, JSON, citations, HTML
       └─▶ orchestration.*
               └─▶ spawn_subagent ──▶ SubAgent (claude-sonnet)
               └─▶ spawn_parallel ──▶ 3 concurrent SubAgents
                         │ Isolated context · Scoped tools · No parent history
                         ▼
                  SubagentResult { findings, sources, summary, confidence }
                         │
                         ▼
              merge_results → synthesise → write_report
```

---

## Five Brief Requirements

| Requirement | Implementation | Location |
|---|---|---|
| **50+ tools, 4+ namespaces** | 61 tools, 6 namespaces, model-driven selection | `nexus/core/registry.py` |
| **Subagent orchestration** | Fresh API session, isolated context, scoped tools, `SubagentResult` | `nexus/agents/subagent.py` |
| **Long-horizon execution** | `ContextWindow` compacts at 80% budget; 22-call test suite | `nexus/core/context.py` |
| **Production scaffolding** | structlog, tenacity retries, rate limiter, typed errors, 158 tests, 72% coverage | `nexus/core/` |
| **Composable I/O** | `web.search→web.fetch→document.chunk→memory.store→analysis.synthesise→export.write_report` | `tests/integration/test_real_tools.py` |

---

## Running Tests

```bash
make test           # 158 tests, 72% coverage
make test-unit      # unit only (fast, <5s)
make test-integ     # integration (includes real tool pipelines)
make smoke          # end-to-end mock session, no API key needed
make eval-dry       # eval harness validation
```

---

## API Endpoints

```
GET  /health              Tool count, namespaces, active sessions
GET  /tools               All 61 tools (filter: ?namespace=web)
POST /research            Start async research session
POST /research/sync       Synchronous research (blocks)
GET  /research/{id}       Poll session status
GET  /rate-limits         Current rate limiter utilisation
GET  /registry/summary    Tool registry breakdown
```

---

## Project Structure

```
nexus/
├── agents/          orchestrator.py · subagent.py · parallel.py
├── api/             FastAPI REST interface
├── core/            config · context · errors · executor · rate_limiter · registry · retry · tracer
└── tools/
    ├── web/         search · fetch · academic · fetch_pdf · rss
    ├── document/    chunker · summariser · extractor · sentiment · compare
    ├── memory/      store · graph
    ├── analysis/    synthesiser · fact_checker · planner · trend · risk
    ├── export/      writer · citations · renderer
    └── orchestration/ subagent · parallel · planner · session
tests/
├── unit/            38 core tests + 17 hardening + 43 utility + 24 API + 11 tracer
└── integration/     19 real tool tests + 22-call horizon + subagent isolation + parallel
examples/            upi_india_2024.md — full example output
evals/               harness.py — 5 fixed research questions, 0-100 scoring
scripts/             smoke_test.py · inspect_trace.py
docs/                VIDEO_SCRIPT.md
```

---

## Environment Variables

| Variable | Required | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ | — |
| `BRAVE_API_KEY` | recommended | — (stubs if absent) |
| `SERPER_API_KEY` | fallback | — |
| `ORCHESTRATOR_MODEL` | optional | `claude-opus-4-5` |
| `SUBAGENT_MODEL` | optional | `claude-sonnet-4-5` |
| `ANTHROPIC_RPM` | optional | `50` |
| `LOG_LEVEL` | optional | `INFO` |

---

## Design Decision

**Why a flat 61-tool list instead of phase-gated routing?**

The model gates phases implicitly: it consistently opens with `decompose_question`, proceeds through `web.*`, pivots to `analysis.*` as evidence accumulates, and closes with `export.*`. Encoding this in host-side routing logic duplicates model reasoning and creates brittle state machines. The correct investment is better tool descriptions, not smaller registries. Full discussion in `MEMO.md`.
