# NEXUS — Build Memo

**Domain:** Autonomous Deep Research Agent  
**Stack:** Python 3.11 · Anthropic SDK · FastAPI · structlog · tenacity · httpx · numpy  
**Tests:** 74 passing (38 unit, 36 integration)  
**Tools:** 61 across 6 namespaces

---

## What I Built

NEXUS is a production-shaped autonomous research agent that takes a complex research question, executes a multi-phase investigation using 61 tools across 6 namespaces, optionally spawns parallel subagents for independent sub-topics, and delivers a cited, structured report.

**Tool namespaces (61 total):**
- `web` (12): search, fetch, news, academic, PDF, structured extraction, entity extraction, RSS, sitemaps
- `document` (10): chunk, summarise, extract claims, extract numbers, extract timeline, compare, score relevance, translate, sentiment, generate questions
- `memory` (10): store, retrieve, update, delete, list, hypothesis tracking, contradiction detection, knowledge graph, export, source search
- `analysis` (10): synthesise, fact-check, gap analysis, cross-reference, trend detection, competitive mapping, risk assessment, bias detection, outline generation, completeness scoring
- `export` (8): markdown report, JSON, CSV, citations, HTML render, executive brief, source index, email draft
- `orchestration` (11): spawn_subagent, spawn_parallel (new), decompose_question, plan_research, evaluate_plan, spawn_fact_checker, spawn_deep_diver, merge_results, session_status, checkpoint, request_human_input

**The five requirements, satisfied:**

1. **61 tools, 6 namespaces.** Tool selection is fully model-driven via Anthropic's native tool-use API. The orchestrator has zero conditional dispatch — it passes the full tool list and lets the model decide every call. Tool coherence is maintained by description quality and consistent I/O schemas, not by hand-written routing.

2. **Subagent orchestration.** `orchestration.spawn_subagent` calls `nexus.agents.subagent.run_subagent`, which creates an independent Anthropic API session with a fresh context window, a scoped tool subset, and its own ToolExecutor and ContextWindow. The boundary is real: the subagent cannot read the parent's conversation history. Communication is only through the structured `SubagentResult`. A `spawn_parallel` tool uses `asyncio.gather` with a semaphore to run up to 3 subagents concurrently.

3. **Long-horizon execution.** `ContextWindow` in `nexus/core/context.py` implements explicit compaction: when token usage crosses 80% of budget, the middle of the conversation is summarised in-place while system messages and the last 6 messages are preserved verbatim. Strategy is expressed in code, not documentation. Validated by a 22-tool-call integration test.

4. **Production scaffolding.** `structlog` for structured JSON logging with context-var propagation across async boundaries. `tenacity`-based `@with_retries` on every external call. Sliding-window rate limiters (upgradeable to Redis) on three buckets: `anthropic`, `search`, `scrape`. Typed error hierarchy (`NexusError` → 12 subclasses) with `retryable` flags. FastAPI REST API. Docker deployment. GitHub Actions CI. 74-test suite covering unit and integration paths. JSONL session tracer for submission.

5. **Composable I/O.** The primary chain is `web.search → web.fetch → document.chunk → document.summarise → memory.store → analysis.synthesise → export.write_report`. Each tool's output schema maps directly to the next tool's input schema. Verified by schema-compatibility integration tests.

---

## What I Cut

- **Vector database backend for memory.** The current MemoryStore uses bag-of-words cosine similarity over a shared vocabulary built at runtime. A production deployment would swap this for Qdrant or pgvector. The interface is unchanged; only the backend changes.
- **Playwright screenshots.** `web.screenshot` returns a stub artifact. Headless browser integration was cut to avoid a ~200MB dependency pulling in browser binaries.
- **Redis-backed rate limiting.** The rate limiter uses in-process asyncio locks. The abstraction is in place; swapping to Redis requires only changing the `_Bucket` acquire/release to use `INCR`/`EXPIRE` on a Redis key.
- **Streaming responses on the FastAPI layer.** The `/research/sync` endpoint blocks. A SSE endpoint would stream tool-call events to the client in real time.
- **OpenTelemetry span export.** The OTLP exporter config is present in Settings but the tracer is not wired up. Structured logs carry all the same information.
- **Prompt-driven parallel research.** The `orchestration.spawn_parallel` tool exists and works, but the system prompt doesn't actively guide the model toward using it for independent sub-questions. Prompt engineering here would cut wall-clock time 3–5× on complex questions.
- **Gold-standard eval answers.** The eval harness scores structural completeness (did it make 20+ tool calls? did it write a report?) rather than factual accuracy. A proper eval would compare synthesised answers against ground-truth claims.

---

## Additional Time Would Have Addressed

- Replacing BoW memory retrieval with `sentence-transformers/all-MiniLM-L6-v2` for semantic search that degrades gracefully on novel terminology.
- A streaming CLI that prints each tool call as it happens, with Rich live-display, so users see the agent working rather than waiting for a terminal result.
- Persistent session resumption from checkpoints: loading a `.nexus_sessions/*.json` file and replaying the MemoryStore state, allowing interrupted sessions to continue.
- An eval harness that runs NEXUS against 20+ research questions with gold-standard answers and scores output quality on factual accuracy, source diversity, and report completeness.
- System prompt tuning to actively guide parallel research: when the orchestrator has 4+ independent sub-questions, it should default to `spawn_parallel` rather than serial investigation.

---

## Design Decision I Would Defend

**Single flat tool list passed to the model vs. namespace-gated routing.**

An engineer might reasonably argue: "Give the model only 10–12 tools at a time, gated by which phase of research you're in. This reduces hallucinated tool calls and improves latency."

I disagree, and I would defend the flat 61-tool list for three reasons:

1. **The model already does phase gating implicitly.** Claude with a good system prompt consistently opens with `orchestration.decompose_question`, proceeds through `web.*` tools, pivots to `analysis.*` as findings accumulate, and closes with `export.*`. Explicit phase routing in the host code would duplicate reasoning already happening in the model, adding brittle state machines that break when the model decides to re-investigate after synthesis.

2. **Flat lists are more auditable.** Every tool call in the trace was available at the time of the call. With gated tools, a confusing trace requires cross-referencing which phase was active. Flat tools means "the model had full choice; it chose this."

3. **Tool coherence scales with description quality, not registry size.** The Anthropic API selects tools by matching intent to description. At 61 tools, descriptions are the coherence mechanism. Narrowing the list doesn't improve coherence — improving descriptions does. The correct investment is better tool descriptions, not smaller registries.

The legitimate counter-argument is token cost: 61 tool definitions consume ~3,000 input tokens on every API call. For a 30-call session, that's ~90,000 tokens of overhead. This is real and worth measuring. My response: the cost is fixed per call regardless of how many tools the model uses, and it's outweighed by the reduction in orchestrator complexity. In a production system with high query volume, a hybrid approach — full registry for orchestrator, scoped registries for subagents — would be the right call.
