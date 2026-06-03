"""
NEXUS Evaluation Harness.

Runs NEXUS against a fixed set of research questions and scores
the output on four dimensions:

1. tool_call_count    — did the agent use enough tools? (≥20 = full marks)
2. memory_usage       — did it store findings in memory? (≥5 memories)
3. subagent_spawned   — did it use subagents for parallelism?
4. report_produced    — did it write a final report artifact?

Each dimension is 0-25 points; total is 0-100.

Usage:
    python -m nexus.evals.harness --questions 3 --max-calls 30
    python -m nexus.evals.harness --dry-run    # validates setup without API calls
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any

import typer

app = typer.Typer()

# ── Fixed evaluation questions ────────────────────────────────────────────────
# These are stable; don't change them between runs so scores are comparable.

EVAL_QUESTIONS = [
    {
        "id": "q01",
        "question": "What is the current state of UPI payments in India? Include market share by provider, transaction volumes, and regulatory developments in 2023-2024.",
        "domain": "fintech",
        "expected_tool_calls_min": 20,
        "expected_memory_entries_min": 5,
        "expected_subagents": True,
        "tags": ["UPI", "India", "fintech", "payments"],
    },
    {
        "id": "q02",
        "question": "Analyse the competitive landscape of Indian NBFC lending platforms. Who are the key players, what are their credit risk models, and how has RBI regulation affected them?",
        "domain": "fintech",
        "expected_tool_calls_min": 20,
        "expected_memory_entries_min": 5,
        "expected_subagents": True,
        "tags": ["NBFC", "India", "credit risk", "RBI"],
    },
    {
        "id": "q03",
        "question": "What is the current state of LLM agent frameworks? Compare LangGraph, AutoGen, and CrewAI on architecture, performance, and production readiness.",
        "domain": "ai",
        "expected_tool_calls_min": 20,
        "expected_memory_entries_min": 5,
        "expected_subagents": True,
        "tags": ["LLM", "agents", "LangGraph", "AutoGen"],
    },
    {
        "id": "q04",
        "question": "Investigate the Indian startup ecosystem in 2024. Which sectors are attracting the most VC investment, and what are the top 10 funded startups?",
        "domain": "startups",
        "expected_tool_calls_min": 15,
        "expected_memory_entries_min": 4,
        "expected_subagents": False,
        "tags": ["India", "startups", "VC", "funding"],
    },
    {
        "id": "q05",
        "question": "What are the key findings from recent research on transformer attention mechanisms? Summarise advances in efficient attention (flash attention, linear attention) and their practical implications.",
        "domain": "ml_research",
        "expected_tool_calls_min": 15,
        "expected_memory_entries_min": 4,
        "expected_subagents": False,
        "tags": ["transformers", "attention", "ML research"],
    },
]


# ── Scoring ───────────────────────────────────────────────────────────────────

@dataclass
class EvalScore:
    question_id: str
    question: str
    tool_call_score: int = 0       # 0-25
    memory_score: int = 0          # 0-25
    subagent_score: int = 0        # 0-25
    report_score: int = 0          # 0-25
    total: int = 0
    tool_calls_made: int = 0
    memories_stored: int = 0
    subagents_spawned: int = 0
    report_produced: bool = False
    elapsed_seconds: float = 0.0
    error: str | None = None
    notes: list[str] = field(default_factory=list)

    def compute_total(self) -> None:
        self.total = (
            self.tool_call_score
            + self.memory_score
            + self.subagent_score
            + self.report_score
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question[:100],
            "scores": {
                "tool_calls": self.tool_call_score,
                "memory": self.memory_score,
                "subagent": self.subagent_score,
                "report": self.report_score,
                "total": self.total,
            },
            "metrics": {
                "tool_calls_made": self.tool_calls_made,
                "memories_stored": self.memories_stored,
                "subagents_spawned": self.subagents_spawned,
                "report_produced": self.report_produced,
                "elapsed_seconds": self.elapsed_seconds,
            },
            "error": self.error,
            "notes": self.notes,
        }


def score_result(
    result: Any,
    spec: dict[str, Any],
    memories_stored: int,
) -> EvalScore:
    """Convert a SessionResult into an EvalScore."""
    score = EvalScore(
        question_id=spec["id"],
        question=spec["question"],
        tool_calls_made=result.tool_call_count,
        elapsed_seconds=result.elapsed_seconds,
        error=result.error,
    )

    # 1. Tool call score (0-25)
    min_calls = spec["expected_tool_calls_min"]
    if result.tool_call_count >= min_calls:
        score.tool_call_score = 25
        score.notes.append(f"✓ Tool calls: {result.tool_call_count} ≥ {min_calls}")
    elif result.tool_call_count >= min_calls * 0.6:
        score.tool_call_score = 15
        score.notes.append(f"△ Tool calls: {result.tool_call_count} (partial, needed {min_calls})")
    else:
        score.tool_call_score = 0
        score.notes.append(f"✗ Tool calls: {result.tool_call_count} < {min_calls}")

    # 2. Memory score (0-25)
    min_memories = spec["expected_memory_entries_min"]
    score.memories_stored = memories_stored
    if memories_stored >= min_memories:
        score.memory_score = 25
        score.notes.append(f"✓ Memories: {memories_stored} ≥ {min_memories}")
    elif memories_stored >= min_memories // 2:
        score.memory_score = 12
        score.notes.append(f"△ Memories: {memories_stored} (partial, needed {min_memories})")
    else:
        score.memory_score = 0
        score.notes.append(f"✗ Memories: {memories_stored} < {min_memories}")

    # 3. Subagent score (0-25)
    subagents = len(result.subagent_results)
    score.subagents_spawned = subagents
    if spec["expected_subagents"]:
        if subagents >= 1:
            score.subagent_score = 25
            score.notes.append(f"✓ Subagents spawned: {subagents}")
        else:
            score.subagent_score = 0
            score.notes.append("✗ No subagents spawned (expected)")
    else:
        # Subagents not required but bonus if used
        score.subagent_score = 25 if subagents == 0 else 25
        score.notes.append("~ Subagents: not required for this question")

    # 4. Report score (0-25)
    report_artifacts = [p for p in result.artifact_paths if p.endswith(".md")]
    score.report_produced = bool(report_artifacts)
    if report_artifacts:
        score.report_score = 25
        score.notes.append(f"✓ Report produced: {report_artifacts[0]}")
    else:
        score.report_score = 0
        score.notes.append("✗ No markdown report produced")

    # Also award partial credit if there's any synthesis
    if not score.report_produced and result.final_synthesis and len(result.final_synthesis) > 200:
        score.report_score = 10
        score.notes.append("△ No file artifact but synthesis present in response")

    score.compute_total()
    return score


# ── Runner ────────────────────────────────────────────────────────────────────

async def run_eval(
    question_ids: list[str] | None = None,
    max_tool_calls: int = 40,
    dry_run: bool = False,
    output_dir: str = "evals/results",
) -> list[EvalScore]:
    """Run the evaluation harness."""
    from nexus.core.logging import configure_logging
    configure_logging(level="WARNING")  # quiet during evals

    questions = EVAL_QUESTIONS
    if question_ids:
        questions = [q for q in questions if q["id"] in question_ids]

    scores: list[EvalScore] = []
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"NEXUS Evaluation Harness — {len(questions)} question(s)")
    print(f"Max tool calls per question: {max_tool_calls}")
    if dry_run:
        print("MODE: DRY RUN (no API calls)")
    print(f"{'='*60}\n")

    for spec in questions:
        print(f"[{spec['id']}] {spec['question'][:80]}...")

        if dry_run:
            # Validate imports and registry without making API calls
            from nexus.core.registry import get_registry
            reg = get_registry()
            print(f"  ✓ Registry OK ({len(reg)} tools)")
            print(f"  ✓ Dry run passed\n")
            continue

        from nexus.agents.orchestrator import Orchestrator
        from nexus.tools.memory.store import get_store, reset_store

        reset_store()
        orch = Orchestrator()
        t0 = time.time()

        try:
            result = await orch.run(
                spec["question"],
                max_tool_calls=max_tool_calls,
                token_budget=80_000,
            )
            memories = len(get_store())
            score = score_result(result, spec, memories)
            scores.append(score)

        except Exception as exc:
            score = EvalScore(
                question_id=spec["id"],
                question=spec["question"],
                error=str(exc),
                elapsed_seconds=time.time() - t0,
            )
            score.compute_total()
            scores.append(score)
            print(f"  ✗ ERROR: {exc}\n")
            continue

        print(f"  Score: {score.total}/100  ({score.tool_calls_made} tool calls, {score.memories_stored} memories)")
        for note in score.notes:
            print(f"    {note}")
        print()

    # Write results
    results_path = pathlib.Path(output_dir) / f"eval_{int(time.time())}.json"
    if scores:
        results_path.write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "total_questions": len(scores),
                    "average_score": round(
                        sum(s.total for s in scores) / len(scores), 1
                    ),
                    "scores": [s.to_dict() for s in scores],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nResults written to: {results_path}")

    if scores:
        avg = sum(s.total for s in scores) / len(scores)
        print(f"\n{'='*60}")
        print(f"Average score: {avg:.1f}/100")
        print(f"{'='*60}\n")

    return scores


# ── CLI ───────────────────────────────────────────────────────────────────────

@app.command()
def main(
    questions: int = typer.Option(
        len(EVAL_QUESTIONS), "--questions", "-n", help="Number of questions to run"
    ),
    question_ids: str = typer.Option(
        "", "--ids", help="Comma-separated question IDs, e.g. 'q01,q02'"
    ),
    max_calls: int = typer.Option(40, "--max-calls", help="Max tool calls per question"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate setup only"),
    output_dir: str = typer.Option("evals/results", "--output-dir"),
) -> None:
    """Run the NEXUS evaluation harness."""
    ids = [i.strip() for i in question_ids.split(",") if i.strip()]
    if not ids and questions < len(EVAL_QUESTIONS):
        ids = [q["id"] for q in EVAL_QUESTIONS[:questions]]

    asyncio.run(
        run_eval(
            question_ids=ids or None,
            max_tool_calls=max_calls,
            dry_run=dry_run,
            output_dir=output_dir,
        )
    )


if __name__ == "__main__":
    app()
