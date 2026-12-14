"""Strict write-group tests: W1 (rollback) and W2 (retry after rollback)."""

from __future__ import annotations

import json
from dataclasses import replace

from smolagents.guard import TEST_FIX, TaskKind, WriteOpState
from tests.fixtures.guard import multi_tool_call


GOOD_ONE = ("apply_patch", {"path": "lib/one.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"})
BAD_TWO = ("apply_patch", {"path": "lib/two.py", "old_text": "MISSING", "new_text": "X"})
GOOD_TWO = ("apply_patch", {"path": "lib/two.py", "old_text": "OTHER = 2", "new_text": "OTHER = 3"})


def _profile():
    return replace(
        TEST_FIX,
        requires_approval_for_writes=False,
        allowed_write_globs=("app.py", "lib/*"),
    )


def test_w1_failed_write_rolls_back_the_whole_group(guard_factory, repo):
    harness, _ = guard_factory(
        [multi_tool_call([GOOD_ONE, BAD_TWO])],
        task_kind=TaskKind.FIX,
        profile=_profile(),
    )

    harness.run("write both files")

    assert (repo / "lib" / "one.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (repo / "lib" / "two.py").read_text(encoding="utf-8") == "OTHER = 2\n"
    states = sorted(op.state.value for op in harness.runtime.state.ops)
    assert states == ["FAILED", "ROLLED_BACK"]


def test_w1_rollback_is_reported_to_the_model(guard_factory, repo):
    harness, _ = guard_factory(
        [multi_tool_call([GOOD_ONE, BAD_TWO])],
        task_kind=TaskKind.FIX,
        profile=_profile(),
    )

    harness.run("write both files")

    step = next(item for item in harness.agent.memory.steps if getattr(item, "observations", None))
    payloads = [json.loads(line) for line in step.observations.splitlines()]
    rolled = [payload for payload in payloads if payload.get("decision") == "ROLLED_BACK"]
    assert rolled, payloads
    assert all("rolled back" in payload["reason"] for payload in rolled)
    assert any(payload["ok"] is False for payload in payloads)


def test_w1_write_group_is_audited(guard_factory):
    harness, _ = guard_factory(
        [multi_tool_call([GOOD_ONE, BAD_TWO])],
        task_kind=TaskKind.FIX,
        profile=_profile(),
    )

    harness.run("write both files")

    types = [event["type"] for event in harness.runtime.audit.timeline(harness.runtime.run_id)]
    assert "write_group_rolled_back" in types
    assert types.count("write_prepared") == 2
    assert "write_committed" not in types


def test_w2_retry_after_rollback_commits_every_write(guard_factory, repo):
    harness, _ = guard_factory(
        [multi_tool_call([GOOD_ONE, BAD_TWO]), multi_tool_call([GOOD_ONE, GOOD_TWO])],
        task_kind=TaskKind.FIX,
        profile=_profile(),
    )

    harness.run("retry the whole group")

    assert (repo / "lib" / "one.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "lib" / "two.py").read_text(encoding="utf-8") == "OTHER = 3\n"
    committed = [op for op in harness.runtime.state.ops if op.state is WriteOpState.COMMITTED]
    assert len(committed) == 2
    assert {op.path for op in committed} == {"lib/one.py", "lib/two.py"}


def test_w2_workspace_fingerprint_is_restored_after_a_rollback(guard_factory):
    harness, _ = guard_factory(
        [multi_tool_call([GOOD_ONE, BAD_TWO])],
        task_kind=TaskKind.FIX,
        profile=_profile(),
    )
    baseline = harness.runtime.current_fingerprint()

    harness.run("write both files")

    assert harness.runtime.current_fingerprint() == baseline
