"""Completion check tests: H1 and H2 at the unit level."""

from __future__ import annotations

import pytest

from smolagents.guard import CompletionError, Evidence, TaskKind, WriteOp, WriteOpState


FIX_DELIVERABLE = {
    "summary": "Fixed add() so that it returns the sum instead of the difference.",
    "changed_files": ["app.py"],
    "test_command": "pytest",
}


def _commit_write(runtime, path: str = "app.py") -> None:
    runtime.state.ops.append(
        WriteOp(
            op_id=f"op-{path.replace('/', '-')}",
            group_id="g0001",
            tool_call_id="call_write",
            tool_name="apply_patch",
            path=path,
            args_digest="digest",
            state=WriteOpState.COMMITTED,
        )
    )
    runtime.save_state()


def test_h1_non_object_final_answer_is_rejected(guard_factory):
    harness, _ = guard_factory([])

    with pytest.raises(CompletionError) as error:
        harness.completion("definitely not an object")

    assert error.value.rule == "deliverable_shape"


def test_h1_summary_too_short_is_rejected(guard_factory):
    harness, _ = guard_factory([])

    with pytest.raises(CompletionError) as error:
        harness.completion({"summary": "nope"})

    assert error.value.rule == "deliverable_shape"


def test_h2_stale_test_evidence_is_rejected_and_invalidated(guard_factory, repo):
    harness, _ = guard_factory([], task_kind=TaskKind.FIX)
    runtime = harness.runtime
    _commit_write(runtime)
    runtime.state.evidence.append(
        Evidence(
            evidence_id="ev-1",
            tool_call_id="call_tests",
            kind="test_run",
            path="all",
            passed=True,
            exit_code=0,
            workspace_fingerprint=runtime.current_fingerprint(),
        )
    )

    (repo / "app.py").write_text("def add(a, b):\n    return a + b + 1\n", encoding="utf-8")

    with pytest.raises(CompletionError) as error:
        harness.completion(FIX_DELIVERABLE)

    assert error.value.rule == "stale_test_evidence"
    assert runtime.state.evidence[0].valid is False
    assert runtime.state.evidence[0].invalidated_reason


def test_h2_fresh_test_evidence_is_accepted(guard_factory, repo):
    harness, _ = guard_factory([], task_kind=TaskKind.FIX)
    runtime = harness.runtime
    _commit_write(runtime)
    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    runtime.state.workspace_fingerprint = runtime.current_fingerprint()
    runtime.state.evidence.append(
        Evidence(
            evidence_id="ev-1",
            tool_call_id="call_tests",
            kind="test_run",
            path="all",
            passed=True,
            exit_code=0,
            workspace_fingerprint=runtime.current_fingerprint(),
        )
    )

    assert harness.completion(FIX_DELIVERABLE) is True
    assert runtime.state.status.value == "COMPLETED"


def test_missing_test_evidence_is_rejected(guard_factory):
    harness, _ = guard_factory([], task_kind=TaskKind.FIX)
    _commit_write(harness.runtime)

    with pytest.raises(CompletionError) as error:
        harness.completion(FIX_DELIVERABLE)

    assert error.value.rule == "missing_test_evidence"


def test_changed_files_must_match_the_recorded_writes(guard_factory):
    harness, _ = guard_factory([], task_kind=TaskKind.FIX)
    _commit_write(harness.runtime)
    deliverable = dict(FIX_DELIVERABLE, changed_files=["lib/one.py"])

    with pytest.raises(CompletionError) as error:
        harness.completion(deliverable)

    assert error.value.rule == "changed_files_mismatch"


def test_understand_finding_requires_matching_read_evidence(guard_factory):
    harness, _ = guard_factory([])
    deliverable = {
        "summary": "The helper module doubles a value.",
        "findings": [
            {
                "path": "src/pkg.py",
                "start_line": 4,
                "end_line": 5,
                "claim": "double multiplies by two",
                "evidence_call_id": "call_missing",
            }
        ],
        "unanswered": [],
    }

    with pytest.raises(CompletionError) as error:
        harness.completion(deliverable)

    assert error.value.rule == "finding_evidence"


def test_understand_finding_outside_the_cited_window_is_rejected(guard_factory):
    harness, _ = guard_factory([])
    harness.runtime.add_evidence(
        Evidence(
            evidence_id="ev-1",
            tool_call_id="call_read",
            kind="read",
            path="src/pkg.py",
            start_line=1,
            end_line=3,
            workspace_fingerprint=harness.runtime.current_fingerprint(),
        )
    )
    deliverable = {
        "summary": "The helper module doubles a value.",
        "findings": [
            {
                "path": "src/pkg.py",
                "start_line": 4,
                "end_line": 5,
                "claim": "double multiplies by two",
                "evidence_call_id": "call_read",
            }
        ],
        "unanswered": [],
    }

    with pytest.raises(CompletionError) as error:
        harness.completion(deliverable)

    assert error.value.rule == "finding_evidence"


def test_understand_finding_with_matching_evidence_is_accepted(guard_factory):
    harness, _ = guard_factory([])
    harness.runtime.add_evidence(
        Evidence(
            evidence_id="ev-1",
            tool_call_id="call_read",
            kind="read",
            path="src/pkg.py",
            start_line=1,
            end_line=6,
            workspace_fingerprint=harness.runtime.current_fingerprint(),
        )
    )
    deliverable = {
        "summary": "The helper module doubles a value.",
        "findings": [
            {
                "path": "src/pkg.py",
                "start_line": 4,
                "end_line": 5,
                "claim": "double multiplies by two",
                "evidence_call_id": "call_read",
            }
        ],
        "unanswered": [],
    }

    assert harness.completion(deliverable) is True


def test_understand_run_rejects_a_committed_write(guard_factory):
    harness, _ = guard_factory([])
    _commit_write(harness.runtime)
    deliverable = {
        "summary": "The helper module doubles a value.",
        "findings": [
            {
                "path": "src/pkg.py",
                "start_line": 4,
                "end_line": 5,
                "claim": "double multiplies by two",
                "evidence_call_id": "call_read",
            }
        ],
        "unanswered": [],
    }

    with pytest.raises(CompletionError) as error:
        harness.completion(deliverable)

    assert error.value.rule == "read_only_violation"


def test_partial_state_blocks_completion(guard_factory):
    harness, _ = guard_factory([], task_kind=TaskKind.FIX)
    harness.runtime.state.ops.append(
        WriteOp(
            op_id="op-unknown",
            group_id="g0001",
            tool_call_id="call_w",
            tool_name="apply_patch",
            path="app.py",
            args_digest="digest",
            state=WriteOpState.UNKNOWN_RESULT,
        )
    )

    with pytest.raises(CompletionError) as error:
        harness.completion(FIX_DELIVERABLE)

    assert error.value.rule == "partial_state"
