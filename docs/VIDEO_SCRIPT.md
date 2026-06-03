# NEXUS Video Walkthrough Script
## 3–5 Minute Submission Video

---

### [0:00–0:30] HOOK — What it does

> "NEXUS is an autonomous research agent I built in five days. You give it a research question, it decomposes it, spawns parallel subagents to investigate sub-topics concurrently, accumulates findings in a memory store, and delivers a cited markdown report. I'm going to walk you through the build, show you the most substantive piece of code, and tell you about the one moment where I and the model genuinely disagreed."

**[SHOW]** Terminal: `make smoke` → all 5 checks pass, trace written, report created.

---

### [0:30–1:00] ARCHITECTURE OVERVIEW

> "There are 61 tools across 6 namespaces. The orchestrator — running on claude-opus — gets the entire flat tool list on every API call. There's no routing logic in my code. The model decides every tool call from the full 61-tool menu."

**[SHOW]** `nexus/core/registry.py` — the `_TOOL_DEFINITIONS` list. Scroll through the 6 namespaces. Point to the output_schema fields.

> "The output_schema is the key to requirement 5 — composable I/O. `web.search` returns `results[].url`. `web.fetch` requires `url` as input. The schemas are what make tools chain without any glue code."

---

### [1:00–1:50] THE MOST SUBSTANTIVE CODE — Subagent isolation

> "Requirement 2 says the subagent boundary must be real context isolation, not a function call relabelled. Here's how I did it."

**[SHOW]** `nexus/agents/subagent.py` — `_run_subagent_inner()` function.

> "This is a completely independent Anthropic API session. Fresh context window. Its own ToolExecutor. Its own ContextWindow with a budget capped at 25% of the parent's. The subagent gets a task string and a context dict. It cannot read the parent's conversation history — there's no mechanism to pass it."

**[POINT TO]** Line where `ContextWindow(budget=min(40_000, ...))` is created.

> "The parent passes a structured context dict as plain data inside the first user message. The subagent returns a JSON `SubagentResult`. Parent and child communicate only through that structured boundary."

**[SHOW]** The `SubagentResult.to_dict()` return value.

---

### [1:50–2:30] CONTEXT MANAGEMENT IN CODE

> "Requirement 3 says the context strategy must be expressed in code, not left implicit. Here's mine."

**[SHOW]** `nexus/core/context.py` — the `_compact()` method.

> "When token usage hits 80% of budget, `_compact()` fires. It identifies the middle section of the conversation — everything after the system prompt and before the last 6 messages — and replaces it with a single bullet-list summary. The system prompt and recent messages are always preserved verbatim."

**[POINT TO]** The `warn_at * budget` comparison and the slice indices.

> "This is the decision I'd defend: I chose a naive summarisation strategy — just concatenating truncated message content — instead of making another LLM call to produce a proper summary. The tradeoff: it's fast, it's deterministic, and it never fails. The cost: it loses nuance. A production upgrade would make the LLM summarise the middle. The placeholder is explicit about what it cuts."

---

### [2:30–3:20] LONG-HORIZON DEMO — 22 tool calls

> "Let me show you the test that validates requirement 3 — 22 tool calls in sequence without losing coherence."

**[SHOW]** `tests/integration/test_long_horizon.py` — `_build_20_call_sequence()`.

> "The sequence mirrors a real research arc: decompose, plan, search, fetch, extract numbers, store findings, search again, extract claims, store again, check session status, spawn a subagent for deep dive, cross-reference, retrieve all memories, identify gaps, synthesise, generate citations, write report, score completeness, end turn. That's 22 tool calls in order."

**[SHOW]** The assertion: `assert result.tool_call_count >= 20`.

> "The test passes. The coherence check is structural: memory stores always precede synthesis. The model doesn't skip to synthesis before accumulating evidence."

---

### [3:20–3:50] PRODUCTION SCAFFOLDING

> "Production requirements: I'll do these fast."

**[SHOW]** Each file, 5 seconds each:

- `nexus/core/rate_limiter.py` — "Sliding window, three buckets, async semaphore. Redis-upgradeable without changing call sites."
- `nexus/core/retry.py` — "`@with_retries` decorator. Exponential backoff. Retryable flag on every error class determines whether tenacity retries."
- `nexus/core/tracer.py` — "JSONL trace file. Every event. This file is what I'm submitting as the session trace."
- `nexus/core/errors.py` — "12-class hierarchy. Every error has a retryable flag. The orchestrator catches NexusError and decides retry vs skip."

---

### [3:50–4:30] THE MOMENT WE DIVERGED

> "The model and I disagreed on how to handle context compaction."

> "My first instinct was to call the LLM to summarise the middle of the conversation when budget pressure hit. The model suggested — when I described the design in a prompt — that I should use a 'rolling window' instead: just drop old messages and keep a fixed tail."

> "I rejected that. A rolling window loses findings that haven't been stored in memory yet. If the model fetched a document and extracted a key statistic but hadn't called `memory.store` yet, dropping that message loses the statistic entirely."

> "My solution: bullet-list compaction that preserves the content of dropped messages in a summary block, and a hard rule in the system prompt — 'store every significant finding in memory immediately after discovering it.' The compaction is a safety net. The real solution is memory-first discipline."

> "The model wanted to optimize for simplicity. I optimized for correctness under adversarial conditions."

---

### [4:30–5:00] WHAT I CUT AND WHAT'S NEXT

> "MEMO.md has the full list. Three things I'd address with more time:

> One: the memory store uses bag-of-words cosine similarity. It works, but replacing it with sentence-transformers would give semantic retrieval that degenerates gracefully on novel vocabulary.

> Two: I have the parallel subagent tool — `orchestration.spawn_parallel` — but the orchestrator prompt doesn't actively guide the model toward using it. Prompt engineering to make parallel research the default for independent sub-questions would cut wall-clock time significantly.

> Three: the eval harness scores against 5 fixed questions. I'd want 20+ questions with gold-standard answers to measure factual accuracy, not just structural completeness."

> "NEXUS is at github.com/keshavloma1081-ctrl/nexus. Session trace is in `.nexus_sessions/`. Report artifacts are in `artifacts/`. Thanks."

---

## Screen recording checklist

- [ ] `make smoke` — all 5 checks pass
- [ ] `nexus tools` — show 61 tools
- [ ] `cat .nexus_sessions/sess-*.jsonl | head -20` — show trace events
- [ ] `cat artifacts/report_*.md | head -30` — show report
- [ ] Open `nexus/agents/subagent.py` in editor — scroll `_run_subagent_inner`
- [ ] Open `nexus/core/context.py` — point to `_compact()`
- [ ] Open `tests/integration/test_long_horizon.py` — scroll sequence
- [ ] `make test` — show 74 passing
