#!/usr/bin/env python
"""
NEXUS Trace Inspector — read and pretty-print a JSONL session trace.

Usage:
    python scripts/inspect_trace.py                          # latest trace
    python scripts/inspect_trace.py .nexus_sessions/sess-abc.jsonl
    python scripts/inspect_trace.py --all                    # list all traces
    python scripts/inspect_trace.py --full                   # dump all events
"""
from __future__ import annotations
import json
import pathlib
import sys

# Allow running from any working directory
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from datetime import datetime


def _find_latest_trace() -> pathlib.Path | None:
    session_dir = pathlib.Path(".nexus_sessions")
    if not session_dir.exists():
        return None
    traces = sorted(session_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return traces[-1] if traces else None


def _fmt_ts(ts: float) -> str:
    return datetime.utcfromtimestamp(ts).strftime("%H:%M:%S")


def _ns_icon(tool: str) -> str:
    ns = tool.split(".")[0] if "." in tool else tool
    return {"web": "🌐", "document": "📄", "memory": "🧠",
            "analysis": "🔬", "export": "📤", "orchestration": "🤖"}.get(ns, "🔧")


def _load(path: pathlib.Path) -> list[dict]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def _summarise(events: list[dict]) -> dict:
    tool_calls = [e for e in events if e["event_type"] == "tool_call"]
    errors = [e for e in events if e["event_type"] == "tool_error"]
    subagents = [e for e in events if e["event_type"] == "subagent_start"]
    compactions = [e for e in events if e["event_type"] == "context_compaction"]
    end = next((e for e in events if e["event_type"] == "session_end"), {})

    counts: dict[str, int] = {}
    for tc in tool_calls:
        name = tc.get("tool", tc.get("data", {}).get("tool", "unknown"))
        counts[name] = counts.get(name, 0) + 1

    return {
        "total_events": len(events),
        "total_tool_calls": len(tool_calls),
        "total_errors": len(errors),
        "subagents": len(subagents),
        "compactions": len(compactions),
        "tool_dist": sorted(counts.items(), key=lambda x: -x[1]),
        "success": end.get("success"),
        "elapsed_s": end.get("elapsed_s"),
        "artifact_paths": end.get("artifact_paths", []),
    }


def print_summary(path: pathlib.Path) -> None:
    events = _load(path)
    s = _summarise(events)

    start_ev = next((e for e in events if e["event_type"] == "session_start"), {})
    end_ev = next((e for e in events if e["event_type"] == "session_end"), {})

    print(f"\n{'='*65}")
    print(f"  NEXUS Session Trace: {path.name}")
    print(f"{'='*65}")

    if start_ev:
        print(f"\n  Question : {start_ev.get('question', '?')[:80]}")
        print(f"  Model    : {start_ev.get('model', '?')}")
        print(f"  Tools    : {start_ev.get('tool_count', '?')}")

    print(f"\n  {'─'*60}")
    print(f"  Events         : {s['total_events']}")
    print(f"  Tool calls     : {s['total_tool_calls']}")
    print(f"  Errors         : {s['total_errors']}")
    print(f"  Subagents      : {s['subagents']}")
    print(f"  Compactions    : {s['compactions']}")
    print(f"  Elapsed        : {end_ev.get('elapsed_s', '?')}s")
    print(f"  Success        : {'✅' if s['success'] else '❌'}")

    if s["artifact_paths"]:
        print(f"\n  Artifacts:")
        for p in s["artifact_paths"]:
            print(f"    • {p}")

    # Timeline
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    if tool_events:
        print(f"\n  {'─'*60}")
        print(f"  Tool Call Timeline ({len(tool_events)} calls):\n")
        for tc in tool_events:
            ts = _fmt_ts(tc["timestamp"])
            tool = tc.get("tool", "?")
            num = tc.get("call_number", "?")
            inp = tc.get("input", {})
            hint = ""
            for key in ["query", "content", "task", "url", "title", "claim", "text"]:
                if key in inp:
                    val = str(inp[key])[:55].replace("\n", " ")
                    hint = f' → {key}="{val}"'
                    break
            print(f"    {ts} [{num:>3}] {_ns_icon(tool)} {tool}{hint}")

    # Errors
    err_events = [e for e in events if e["event_type"] == "tool_error"]
    if err_events:
        print(f"\n  {'─'*60}")
        print(f"  Errors ({len(err_events)}):")
        for err in err_events:
            ts = _fmt_ts(err["timestamp"])
            print(f"    {ts} ⚠️  {err.get('tool','?')} — {err.get('message','?')[:70]}")

    # Token usage
    llm_resps = [e for e in events if e["event_type"] == "llm_response"]
    if llm_resps:
        total_in = sum(e.get("input_tokens", 0) for e in llm_resps)
        total_out = sum(e.get("output_tokens", 0) for e in llm_resps)
        print(f"\n  {'─'*60}")
        print(f"  Token Usage:")
        print(f"    Input  : {total_in:,}")
        print(f"    Output : {total_out:,}")
        print(f"    Calls  : {len(llm_resps)}")

    print(f"\n{'='*65}\n")


def print_full(path: pathlib.Path) -> None:
    for ev in _load(path):
        ts = _fmt_ts(ev["timestamp"])
        etype = ev["event_type"]
        payload = {k: v for k, v in ev.items()
                   if k not in ("event_id", "event_type", "session_id", "timestamp", "ts_human")}
        print(f"[{ts}] {etype}")
        print(f"  {json.dumps(payload, default=str)[:200]}")


def list_all() -> None:
    session_dir = pathlib.Path(".nexus_sessions")
    traces = sorted(session_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not traces:
        print("No traces found in .nexus_sessions/")
        return
    print(f"\n{'─'*65}")
    print(f"  NEXUS Session Traces ({len(traces)} found)")
    print(f"{'─'*65}")
    for t in traces:
        mtime = datetime.utcfromtimestamp(t.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        size_kb = t.stat().st_size // 1024
        try:
            lines = t.read_text().splitlines()
            calls = sum(1 for l in lines if '"tool_call"' in l)
            ok = any('"success": true' in l for l in lines if '"session_end"' in l)
            status = "✅" if ok else "❌"
        except Exception:
            calls, status = "?", "?"
        print(f"  {status} {mtime}  {t.name}  ({calls} calls, {size_kb}KB)")
    print()


def main() -> None:
    args = sys.argv[1:]
    if "--all" in args or "-l" in args:
        list_all()
        return

    if args and not args[0].startswith("-"):
        path = pathlib.Path(args[0])
    else:
        path = _find_latest_trace()
        if path is None:
            print("No traces found. Run: nexus research 'Your question'")
            sys.exit(1)

    if not path.exists():
        print(f"Trace not found: {path}")
        sys.exit(1)

    if "--full" in args or "-f" in args:
        print_full(path)
    else:
        print_summary(path)


if __name__ == "__main__":
    main()
