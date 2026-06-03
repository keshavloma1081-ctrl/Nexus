# NEXUS Example Outputs

This directory contains example outputs from NEXUS research sessions.

## upi_india_2024.md

A full research report on the state of UPI payments in India in 2024.

**Research question:** "What is the current state of UPI payments in India? Include market share by provider, transaction volumes, and regulatory developments in 2023-2024."

**Session stats:** 24 tool calls · 3 subagents · 2 context compactions · 47s elapsed

**Tool call sequence:**
1. `orchestration.decompose_question` — broke into 5 sub-questions
2. `orchestration.plan_research` — built 24-step plan
3-6. `web.search` × 4 — volume, market share, regulatory, international
7-10. `web.fetch` × 4 — fetched primary sources (NPCI, RBI, ET, Mint)
11-13. `document.extract_numbers` × 3 — extracted financial figures
14-16. `memory.store` × 3 — stored findings per source
17. `orchestration.spawn_parallel` — spawned 2 subagents: one for regulatory, one for international
18. `analysis.fact_check` — verified PhonePe share figure across sources
19. `analysis.cross_reference` — checked Paytm decline narrative
20. `memory.retrieve` — pulled all findings for synthesis
21. `analysis.synthesise` — produced structured synthesis
22. `export.generate_citations` — formatted 5 citations
23. `export.write_report` — wrote this file
24. `analysis.score_completeness` — scored 82/100

**Reproduce:** `nexus research "What is the current state of UPI payments in India?"`
