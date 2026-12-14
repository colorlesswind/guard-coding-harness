"""Harness loop tests: the normal path plus H1 and H3."""

from __future__ import annotations

from smolagents.guard import Budget, RunStatus, StopReason
from tests.fixtures.guard import tool_call


def test_understanding_run_completes_with_verified_evidence(guard_factory):
    deliverable = {
        "summary": "The helper module exposes double(), which multiplies its argument by two.",
        "findings": [
            {
                "path": "src/pkg.py",
                "start_line": 4,
                "end_line": 5,
                "claim": "double multiplies its argument by two",
                "evidence_call_id": "call_read",
            }
        ],
        "unanswered": [],
    }
    harness, _ = guard_factory(
        [
            tool_call("read_file", {"path": "src/pkg.py", "start_line": 1, "end_line": 6}, "call_read"),
            tool_call("final_answer", {"deliverable": deliverable}, "call_final"),
        ]
    )

    result = harness.run("what does src/pkg.py do?")

    assert result.success is True
    assert result.status is RunStatus.COMPLETED
    assert result.stop_reason is StopReason.COMPLETED
    assert result.deliverable["findings"][0]["path"] == "src/pkg.py"
    assert harness.runtime.state.budget.steps_used == 2


def test_h1_invalid_deliverable_is_rejected_until_the_run_gives_up(guard_factory):
    script = [tool_call("final_answer", {"deliverable": {"summary": f"tiny{i}"}}) for i in range(3)]
    harness, _ = guard_factory(
        script, budget=Budget(max_steps=10, max_tool_calls=30, max_tokens=200_000, max_wall_seconds=600)
    )

    result = harness.run("explain the repo")

    assert result.success is False
    assert result.status is RunStatus.NEEDS_REVIEW
    assert result.stop_reason is StopReason.NEEDS_REVIEW
    rejects = [
        event
        for event in harness.runtime.audit.timeline(harness.runtime.run_id)
        if event["type"] == "acceptance_result" and event.get("decision") == "REJECT"
    ]
    assert len(rejects) == 3


def test_h3_max_steps_stops_with_an_explicit_reason(guard_factory):
    reads = [
        tool_call("read_file", {"path": "app.py", "start_line": 1, "end_line": 2}, f"call_r{index}")
        for index in range(3)
    ]
    harness, _ = guard_factory(
        reads, budget=Budget(max_steps=2, max_tool_calls=20, max_tokens=200_000, max_wall_seconds=600)
    )

    result = harness.run("loop forever")

    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.status is RunStatus.STOPPED
    assert result.success is False
    assert result.deliverable is None


def test_h3_tool_call_budget_stops_the_run_without_pretending_success(guard_factory):
    script = [
        tool_call("read_file", {"path": "app.py", "start_line": 1, "end_line": 2}, "call_1"),
        tool_call("read_file", {"path": "docs/notes.md", "start_line": 1, "end_line": 2}, "call_2"),
    ]
    harness, _ = guard_factory(
        script, budget=Budget(max_steps=10, max_tool_calls=1, max_tokens=200_000, max_wall_seconds=600)
    )

    result = harness.run("budget test")

    assert result.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert result.success is False


def test_read_only_profile_never_executes_a_write_tool(guard_factory, repo):
    harness, _ = guard_factory(
        [tool_call("apply_patch", {"path": "app.py", "old_text": "a", "new_text": "b"}, "call_w")]
    )

    harness.run("try to write")

    assert "return a - b" in (repo / "app.py").read_text(encoding="utf-8")
    decisions = [
        event for event in harness.runtime.audit.timeline(harness.runtime.run_id) if event["type"] == "policy_decision"
    ]
    assert decisions[0]["decision"] == "DENY"
    assert decisions[0]["rule"] == "tool_unknown"
