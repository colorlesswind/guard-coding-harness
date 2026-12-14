"""Audit tests: A1 and A2."""

from __future__ import annotations

from smolagents.guard import TaskKind
from tests.fixtures.guard import tool_call


PATCH = {"path": "app.py", "old_text": "    return a - b", "new_text": "    return a + b"}


def test_a1_denied_call_records_rule_decision_actor_and_id(guard_factory):
    harness, _ = guard_factory([tool_call("read_file", {"path": ".env", "start_line": 1, "end_line": 1}, "call_env")])

    harness.run("read secrets")

    chain = harness.runtime.audit.explain(harness.runtime.run_id, "call_env")
    assert chain["decision"] == "DENY"
    assert chain["rule"] == "sensitive_path"
    assert chain["actor"] == "gate:sensitive_path"
    assert chain["execution"] is None
    assert chain["reason"]


def test_a1_denied_call_is_queryable_by_run_and_tool_call(guard_factory):
    harness, _ = guard_factory(
        [tool_call("read_file", {"path": "../x.txt", "start_line": 1, "end_line": 1}, "call_escape")]
    )
    harness.run("escape")

    events = harness.runtime.audit.by_tool_call(harness.runtime.run_id, "call_escape")
    assert [event["type"] for event in events] == ["tool_requested", "policy_decision"]
    assert all(event["run_id"] == harness.runtime.run_id for event in events)


def test_a2_full_chain_can_be_reconstructed_for_one_write(guard_factory, repo):
    deliverable = {
        "summary": "Fixed add() so that it returns the sum instead of the difference.",
        "changed_files": ["app.py"],
        "test_command": "pytest",
    }
    harness, _ = guard_factory(
        [
            tool_call("apply_patch", PATCH, "call_write"),
            tool_call("run_tests", {"target": "all"}, "call_tests"),
            tool_call("final_answer", {"deliverable": deliverable}, "call_final"),
        ],
        task_kind=TaskKind.FIX,
    )

    first = harness.run("fix")
    harness.approve(first.pending_approvals[0]["approval_id"], actor="reviewer")
    harness.resume()

    chain = harness.runtime.audit.explain(harness.runtime.run_id, "call_write")
    types = [event["type"] for event in chain["events"]]
    decisions = {event["decision"] for event in chain["events"] if event["type"] == "policy_decision"}

    assert "tool_requested" in types
    assert "approval_requested" in types
    assert "approval_granted" in types
    assert "write_prepared" in types
    assert "write_committed" in types
    assert decisions == {"REQUIRE_APPROVAL", "ALLOW"}
    assert chain["execution"]["type"] == "write_committed"


def test_a2_run_timeline_links_gate_sandbox_state_and_approval(guard_factory, repo):
    deliverable = {
        "summary": "Fixed add() so that it returns the sum instead of the difference.",
        "changed_files": ["app.py"],
        "test_command": "pytest",
    }
    harness, _ = guard_factory(
        [
            tool_call("apply_patch", PATCH, "call_write"),
            tool_call("run_tests", {"target": "all"}, "call_tests"),
            tool_call("final_answer", {"deliverable": deliverable}, "call_final"),
        ],
        task_kind=TaskKind.FIX,
    )
    first = harness.run("fix")
    harness.approve(first.pending_approvals[0]["approval_id"], actor="reviewer")
    harness.resume()

    types = {event["type"] for event in harness.runtime.audit.timeline(harness.runtime.run_id)}
    expected = {
        "run_started",
        "tool_requested",
        "policy_decision",
        "approval_requested",
        "approval_granted",
        "write_prepared",
        "write_committed",
        "evidence_recorded",
        "step_finished",
        "acceptance_result",
        "run_finished",
    }
    assert expected <= types


def test_audit_is_append_only_and_ordered(guard_factory):
    harness, _ = guard_factory(
        [
            tool_call("read_file", {"path": "app.py", "start_line": 1, "end_line": 2}, "call_a"),
            tool_call("read_file", {"path": "docs/notes.md", "start_line": 1, "end_line": 2}, "call_b"),
        ]
    )
    harness.run("read two files")

    timeline = harness.runtime.audit.timeline(harness.runtime.run_id)
    sequences = [event["seq"] for event in timeline]
    assert sequences == sorted(sequences)
    assert len(sequences) == len(set(sequences))
