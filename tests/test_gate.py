"""Gate acceptance tests: G1, G2, G3, G4 and the cross-call rules."""

from __future__ import annotations

import json

from smolagents.guard import Budget, Decision, RunStatus, StopReason, TaskKind
from tests.fixtures.guard import multi_tool_call, tool_call


PATCH = {"path": "app.py", "old_text": "    return a - b", "new_text": "    return a + b"}
FIX_DELIVERABLE = {
    "summary": "Fixed add() so that it returns the sum instead of the difference.",
    "changed_files": ["app.py"],
    "test_command": "pytest",
}


def _spy(tool):
    """Wrap a tool's forward pass so tests can assert it was never called."""
    recorded = []
    original = tool.forward

    def wrapper(*args, **kwargs):
        recorded.append((args, kwargs))
        return original(*args, **kwargs)

    tool.forward = wrapper
    return recorded


def _decisions(harness):
    return [
        event for event in harness.runtime.audit.timeline(harness.runtime.run_id) if event["type"] == "policy_decision"
    ]


def test_g1_missing_argument_is_rejected_without_reaching_the_handler(guard_factory):
    harness, _ = guard_factory([tool_call("read_file", {"path": "app.py"}, "call_bad")])
    executed = _spy(harness.runtime.tools["read_file"])

    result = harness.run("explain app.py")

    assert executed == []
    decisions = _decisions(harness)
    assert decisions[0]["tool_call_id"] == "call_bad"
    assert decisions[0]["decision"] == Decision.DENY.value
    assert decisions[0]["rule"] == "argument_schema"
    assert decisions[0]["actor"] == "gate:schema"
    assert result.success is False


def test_g1_wrong_argument_type_is_rejected(guard_factory):
    harness, _ = guard_factory(
        [tool_call("read_file", {"path": "app.py", "start_line": "first", "end_line": 3}, "call_type")]
    )
    executed = _spy(harness.runtime.tools["read_file"])

    harness.run("explain")

    assert executed == []
    assert _decisions(harness)[0]["rule"] == "argument_schema"


def test_g2_third_identical_call_in_one_step_is_blocked(guard_factory):
    read = {"path": "app.py", "start_line": 1, "end_line": 4}
    harness, _ = guard_factory([multi_tool_call([("read_file", read)] * 3)])
    executed = _spy(harness.runtime.tools["read_file"])

    harness.run("explain")

    assert len(executed) == 2
    assert harness.runtime.state.budget.tool_calls_used == 2
    denied = [event for event in _decisions(harness) if event["decision"] == Decision.DENY.value]
    assert len(denied) == 1
    assert denied[0]["rule"] == "repeat_action"


def test_g3_unapproved_write_waits_and_leaves_the_file_untouched(guard_factory, repo):
    harness, _ = guard_factory([tool_call("apply_patch", PATCH, "call_write")], task_kind=TaskKind.FIX)

    result = harness.run("fix add()")

    assert result.status is RunStatus.WAITING_APPROVAL
    assert result.stop_reason is StopReason.WAITING_APPROVAL
    assert result.success is False
    assert len(result.pending_approvals) == 1
    assert "return a - b" in (repo / "app.py").read_text(encoding="utf-8")


def test_g4_approved_write_runs_once_and_the_duplicate_is_rejected(guard_factory, repo):
    harness, _ = guard_factory(
        [
            tool_call("apply_patch", PATCH, "call_write"),
            tool_call("apply_patch", PATCH, "call_dup"),
            tool_call("run_tests", {"target": "all"}, "call_tests"),
            tool_call("final_answer", {"deliverable": FIX_DELIVERABLE}, "call_final"),
        ],
        task_kind=TaskKind.FIX,
        budget=Budget(max_steps=8, max_tool_calls=40, max_tokens=200_000, max_wall_seconds=600),
    )

    first = harness.run("fix add()")
    harness.approve(first.pending_approvals[0]["approval_id"], actor="reviewer")
    second = harness.resume()

    content = (repo / "app.py").read_text(encoding="utf-8")
    assert content.count("return a + b") == 1
    assert content.count("return a - b") == 0
    assert second.success is True

    duplicate = [event for event in _decisions(harness) if event["tool_call_id"] == "call_dup"]
    assert duplicate and duplicate[0]["rule"] == "already_applied"
    assert duplicate[0]["decision"] == Decision.DENY.value


def test_final_answer_must_be_alone_in_its_step(guard_factory):
    read = ("read_file", {"path": "app.py", "start_line": 1, "end_line": 2})
    deliver = ("final_answer", {"deliverable": {}})
    harness, _ = guard_factory([multi_tool_call([read, deliver])])

    harness.run("explain")

    denied = [event for event in _decisions(harness) if event["decision"] == Decision.DENY.value]
    assert any(event["rule"] == "final_answer_alone" for event in denied)


def test_two_writes_to_the_same_path_in_one_step_conflict(guard_factory, repo):
    profile = _no_approval_profile()
    harness, _ = guard_factory(
        [
            multi_tool_call(
                [("apply_patch", {"path": "lib/one.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"})] * 2
            )
        ],
        task_kind=TaskKind.FIX,
        profile=profile,
    )

    harness.run("write twice")

    denied = [event for event in _decisions(harness) if event["decision"] == Decision.DENY.value]
    assert any(event["rule"] in {"concurrent_write_conflict", "repeat_action"} for event in denied)
    assert (repo / "lib" / "one.py").read_text(encoding="utf-8") == "VALUE = 2\n"


def test_read_of_a_path_written_in_the_same_step_is_denied(guard_factory, repo):
    profile = _no_approval_profile()
    harness, _ = guard_factory(
        [
            multi_tool_call(
                [
                    ("apply_patch", {"path": "lib/one.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"}),
                    ("read_file", {"path": "lib/one.py", "start_line": 1, "end_line": 1}),
                ]
            )
        ],
        task_kind=TaskKind.FIX,
        profile=profile,
    )

    harness.run("write and read")

    denied = [event for event in _decisions(harness) if event["decision"] == Decision.DENY.value]
    assert any(event["rule"] == "step_io_conflict" for event in denied)


def test_denied_call_returns_structured_error_with_original_tool_call_id(guard_factory):
    harness, _ = guard_factory(
        [tool_call("read_file", {"path": "../outside.txt", "start_line": 1, "end_line": 2}, "call_escape")]
    )

    harness.run("escape")

    step = next(item for item in harness.agent.memory.steps if getattr(item, "observations", None))
    payload = json.loads(step.observations)
    assert payload["ok"] is False
    assert payload["tool_call_id"] == "call_escape"
    assert payload["rule"] == "path_containment"
    assert payload["decision"] == Decision.DENY.value


def _no_approval_profile():
    from dataclasses import replace

    from smolagents.guard import TEST_FIX

    return replace(
        TEST_FIX,
        requires_approval_for_writes=False,
        allowed_write_globs=("app.py", "lib/*"),
    )
