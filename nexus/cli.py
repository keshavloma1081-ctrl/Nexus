"""NEXUS CLI: run research from the command line."""
from __future__ import annotations

import asyncio
import json
import sys

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(name="nexus", help="NEXUS Autonomous Research Agent")
console = Console()


@app.command()
def research(
    question: str = typer.Argument(..., help="Research question"),
    max_calls: int = typer.Option(50, "--max-calls", "-n", help="Max tool calls"),
    budget: int = typer.Option(100_000, "--budget", "-b", help="Token budget"),
    json_output: bool = typer.Option(False, "--json", help="Output raw JSON"),
    log_level: str = typer.Option("INFO", "--log-level"),
):
    """Run a research session and print the result."""
    from nexus.core.logging import configure_logging
    configure_logging(level=log_level)

    console.print(Panel(f"[bold cyan]NEXUS Research Agent[/bold cyan]\n{question}", expand=False))

    async def _run():
        from nexus.agents.orchestrator import Orchestrator
        from nexus.tools.memory.store import reset_store
        reset_store()
        orch = Orchestrator()
        return await orch.run(question, max_tool_calls=max_calls, token_budget=budget)

    result = asyncio.run(_run())

    if json_output:
        print(json.dumps({
            "session_id": result.session_id,
            "success": result.success,
            "tool_calls": result.tool_call_count,
            "elapsed_s": result.elapsed_seconds,
            "artifacts": result.artifact_paths,
            "synthesis": result.final_synthesis,
            "error": result.error,
        }, indent=2))
        return

    if result.success:
        console.print(Panel(result.final_synthesis or "No synthesis produced.", title="[green]Research Complete[/green]"))
    else:
        console.print(Panel(f"[red]Session failed:[/red] {result.error}"))

    # Stats table
    table = Table(title="Session Stats")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Session ID", result.session_id)
    table.add_row("Tool Calls", str(result.tool_call_count))
    table.add_row("Elapsed", f"{result.elapsed_seconds}s")
    table.add_row("Compactions", str(result.context_compactions))
    table.add_row("Artifacts", str(len(result.artifact_paths)))
    console.print(table)

    if result.artifact_paths:
        console.print("\n[bold]Artifacts:[/bold]")
        for p in result.artifact_paths:
            console.print(f"  • {p}")


@app.command()
def tools(namespace: str = typer.Option("", "--namespace", "-n")):
    """List all registered tools."""
    from nexus.core.registry import get_registry
    reg = get_registry()

    if namespace:
        ns_map = reg.by_namespace()
        specs = ns_map.get(namespace, [])
    else:
        specs = reg.all_specs()

    table = Table(title=f"NEXUS Tools ({len(specs)} shown)")
    table.add_column("Name")
    table.add_column("Namespace")
    table.add_column("Rate Limiter")
    table.add_column("Timeout")

    for s in specs:
        table.add_row(s.name, s.namespace, s.rate_limiter or "-", f"{s.timeout_seconds}s")

    console.print(table)
    console.print(f"\nTotal: {len(reg)} tools across {len(reg.by_namespace())} namespaces")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
):
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run(
        "nexus.api.app:app",
        host=host, port=port, reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    app()
