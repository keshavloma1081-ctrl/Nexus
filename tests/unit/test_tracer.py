"""Unit tests for SessionTracer and trace utilities."""
from __future__ import annotations

import json
import pathlib
import pytest

from nexus.core.tracer import SessionTracer, load_trace, summarise_trace


@pytest.fixture
def tracer(tmp_path):
    t = SessionTracer(session_id="test-trace-01", output_dir=str(tmp_path))
    yield t
    try:
        t.close()
    except Exception:
        pass


class TestSessionTracer:
    def test_creates_file(self, tmp_path):
        t = SessionTracer("sess-x", output_dir=str(tmp_path))
        t.record_session_start("Q?", "claude-opus", 60)
        path = t.close()
        assert path.exists()

    def test_session_start_written(self, tmp_path):
        t = SessionTracer("sess-a", output_dir=str(tmp_path))
        t.record_session_start("What is X?", "claude-opus", 60)
        path = t.close()
        events = load_trace(path)
        assert events[0]["event_type"] == "session_start"
        assert events[0]["question"] == "What is X?"

    def test_tool_call_recorded(self, tracer, tmp_path):
        tracer.record_tool_call("web.search", {"query": "test"}, call_number=1)
        path = tracer.close()
        events = load_trace(path)
        tool_events = [e for e in events if e["event_type"] == "tool_call"]
        assert len(tool_events) == 1
        assert tool_events[0]["tool"] == "web.search"
        assert tool_events[0]["call_number"] == 1

    def test_tool_result_recorded(self, tracer, tmp_path):
        tracer.record_tool_result("web.search", {"results": []}, elapsed_s=1.5)
        path = tracer.close()
        events = load_trace(path)
        result_events = [e for e in events if e["event_type"] == "tool_result"]
        assert len(result_events) == 1
        assert result_events[0]["elapsed_s"] == 1.5

    def test_tool_error_recorded(self, tracer, tmp_path):
        tracer.record_tool_error("web.fetch", "network.error", "timeout", retryable=True)
        path = tracer.close()
        events = load_trace(path)
        error_events = [e for e in events if e["event_type"] == "tool_error"]
        assert len(error_events) == 1
        assert error_events[0]["retryable"] is True

    def test_session_end_recorded(self, tracer, tmp_path):
        tracer.record_session_end(
            success=True,
            total_tool_calls=25,
            context_compactions=2,
            artifact_paths=["artifacts/report.md"],
            error=None,
        )
        path = tracer.close()
        events = load_trace(path)
        end_events = [e for e in events if e["event_type"] == "session_end"]
        assert len(end_events) == 1
        assert end_events[0]["success"] is True
        assert end_events[0]["total_tool_calls"] == 25

    def test_subagent_events(self, tracer, tmp_path):
        tracer.record_subagent_start("sa-01", "Investigate UPI", ["web.search"])
        tracer.record_subagent_end("sa-01", success=True, tool_calls_made=5, elapsed_s=12.3)
        path = tracer.close()
        events = load_trace(path)
        types = [e["event_type"] for e in events]
        assert "subagent_start" in types
        assert "subagent_end" in types

    def test_context_compaction_recorded(self, tracer, tmp_path):
        tracer.record_context_compaction(
            messages_dropped=8, new_token_count=12000, compaction_number=1
        )
        path = tracer.close()
        events = load_trace(path)
        comp_events = [e for e in events if e["event_type"] == "context_compaction"]
        assert len(comp_events) == 1
        assert comp_events[0]["messages_dropped"] == 8

    def test_all_events_valid_jsonl(self, tmp_path):
        t = SessionTracer("sess-b", output_dir=str(tmp_path))
        t.record_session_start("Q", "model", 10)
        t.record_tool_call("web.search", {"query": "test"}, 1)
        t.record_tool_result("web.search", {"results": []}, 0.5)
        t.record_session_end(True, 1, 0, [], None)
        path = t.close()

        # Every line must be valid JSON
        lines = path.read_text().strip().split("\n")
        for line in lines:
            parsed = json.loads(line)
            assert "event_type" in parsed
            assert "session_id" in parsed
            assert "timestamp" in parsed

    def test_large_values_truncated(self, tracer, tmp_path):
        big_text = "x" * 10000
        tracer.record_tool_call("web.fetch", {"url": "https://example.com", "text": big_text}, 1)
        path = tracer.close()
        events = load_trace(path)
        call_event = next(e for e in events if e["event_type"] == "tool_call")
        # The truncated value should be shorter than original
        stored_text = call_event["input"].get("text", "")
        assert len(stored_text) < len(big_text)


class TestSummariseTrace:
    def test_summarise_empty_trace(self, tmp_path):
        t = SessionTracer("sess-c", output_dir=str(tmp_path))
        t.record_session_start("Q", "m", 5)
        t.record_session_end(True, 0, 0, [], None)
        path = t.close()
        summary = summarise_trace(path)
        assert summary["total_tool_calls"] == 0
        assert summary["success"] is True

    def test_summarise_counts_tools(self, tmp_path):
        t = SessionTracer("sess-d", output_dir=str(tmp_path))
        for i in range(5):
            t.record_tool_call(f"web.search", {"query": f"q{i}"}, i + 1)
        for i in range(3):
            t.record_tool_call("memory.store", {"content": "x"}, i + 6)
        t.record_session_end(True, 8, 0, [], None)
        path = t.close()
        summary = summarise_trace(path)
        assert summary["total_tool_calls"] == 8
        dist = dict(summary["tool_call_distribution"])
        assert dist["web.search"] == 5
        assert dist["memory.store"] == 3

    def test_summarise_counts_subagents(self, tmp_path):
        t = SessionTracer("sess-e", output_dir=str(tmp_path))
        t.record_subagent_start("sa-1", "task", ["web.search"])
        t.record_subagent_start("sa-2", "task2", ["web.fetch"])
        t.record_session_end(True, 0, 0, [], None)
        path = t.close()
        summary = summarise_trace(path)
        assert summary["subagents_spawned"] == 2
