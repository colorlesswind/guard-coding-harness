"""State, checkpoint and recovery tests: C1-C4."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from smolagents.guard import (
    ResumeVerdictKind,
    RunStatus,
    StepCodec,
    StepCodecError,
    StopReason,
    TaskKind,
    WriteOp,
    WriteOpState,
)
from smolagents.memory import ActionStep, ToolCall
from smolagents.monitoring import AgentLogger, LogLevel, Timing
from smolagents.utils import AgentExecutionError
from tests.fixtures.guard import tool_call


RUNNER = Path(__file__).parent / "fixtures" / "guard_runner.py"


def test_c1_checkpoint_after_each_step_holds_business_state(guard_factory):
    harness, _ = guard_factory([tool_call("read_file", {"path": "app.py", "start_line": 1, "end_line": 3}, "call_r")])
    harness.run("read app.py")

    payload = harness.runtime.checkpoints.latest_payload()

    assert payload is not None
    assert payload["state"]["run_id"] == harness.runtime.run_id
    assert payload["steps"], "the executed step must be part of the checkpoint"
    assert payload["steps"][0]["kind"] == "task"
    assert "plan" in payload
    assert payload["budget"]["steps_used"] >= 1
    assert "pending_approvals" in payload
    assert payload["state"]["evidence"], "read evidence must be recorded"


def test_c2_prepared_write_without_commit_is_classified_as_unknown(guard_factory, repo):
    harness, _ = guard_factory([], task_kind=TaskKind.FIX)
    runtime = harness.runtime
    runtime.state.ops.append(
        WriteOp(
            op_id="op-crash",
            group_id="g0001",
            tool_call_id="call_x",
            tool_name="apply_patch",
            path="app.py",
            args_digest="digest",
            before_hash="before",
            state=WriteOpState.PREPARED,
        )
    )
    runtime.save_state()
    runtime.checkpoints.save(runtime.state, [], reason="crash-simulation")

    verdict = runtime.checkpoints.classify_resume(runtime.state, runtime.current_fingerprint())
    assert verdict.kind is ResumeVerdictKind.UNKNOWN_RESULT

    result = harness.resume()
    assert result.status is RunStatus.NEEDS_REVIEW
    assert result.stop_reason is StopReason.NEEDS_REVIEW
    assert "return a - b" in (repo / "app.py").read_text(encoding="utf-8")


def test_c2_unknown_result_blocks_an_automatic_replay(guard_factory):
    harness, _ = guard_factory([], task_kind=TaskKind.FIX)
    harness.runtime.state.ops.append(
        WriteOp(
            op_id="op-crash",
            group_id="g0001",
            tool_call_id="call_x",
            tool_name="apply_patch",
            path="app.py",
            args_digest="digest",
            state=WriteOpState.UNKNOWN_RESULT,
        )
    )
    harness.runtime.checkpoints.save(harness.runtime.state, [], reason="crash-simulation")

    verdict = harness.runtime.checkpoints.classify_resume(harness.runtime.state, harness.runtime.current_fingerprint())

    assert verdict.kind is ResumeVerdictKind.UNKNOWN_RESULT
    assert "refusing to replay" in verdict.detail


def test_c3_resume_in_a_new_process_restores_progress_without_rewriting(repo):
    run_id = "run-c3"
    started = _run_phase("start", repo, run_id)

    assert started["status"] == "WAITING_APPROVAL"
    assert started["pending"]
    assert "return a - b" in started["file"]

    resumed = _run_phase("resume", repo, run_id)

    assert resumed["success"] is True
    assert resumed["status"] == "COMPLETED"
    assert resumed["first_prompt_has_prior_observation"] is True
    assert resumed["steps_used_after_resume"] > resumed["steps_used_before_resume"]
    assert resumed["committed_paths"] == ["app.py"]
    assert resumed["file"].count("return a + b") == 1


def test_c4_workspace_change_invalidates_the_resume(guard_factory, repo):
    patch = {"path": "app.py", "old_text": "    return a - b", "new_text": "    return a + b"}
    harness, _ = guard_factory([tool_call("apply_patch", patch, "call_w")], task_kind=TaskKind.FIX)

    first = harness.run("fix")
    harness.approve(first.pending_approvals[0]["approval_id"], actor="reviewer")
    (repo / "app.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")

    result = harness.resume()

    assert result.status is RunStatus.NEEDS_REVIEW
    assert result.stop_reason is StopReason.NEEDS_REVIEW
    assert "changed" in result.detail
    assert "return a + b" not in (repo / "app.py").read_text(encoding="utf-8")


def test_step_codec_round_trip_reproduces_the_prompt():
    logger = AgentLogger(level=LogLevel.OFF)
    step = ActionStep(
        step_number=1,
        timing=Timing(start_time=1.0, end_time=2.0),
        model_output="I will read the file",
        tool_calls=[ToolCall(name="read_file", arguments={"path": "app.py"}, id="call_1")],
        observations='{"ok": true, "text": "hello"}',
    )
    failing = ActionStep(
        step_number=2,
        timing=Timing(start_time=3.0, end_time=4.0),
        tool_calls=[ToolCall(name="apply_patch", arguments={"path": "app.py"}, id="call_2")],
        error=AgentExecutionError("patch failed", logger),
    )
    codec = StepCodec()

    restored = codec.decode(codec.encode([step, failing]), logger)

    assert _messages(step) == _messages(restored[0])
    assert _messages(failing) == _messages(restored[1])
    assert isinstance(restored[1].error, AgentExecutionError)


def test_unknown_checkpoint_schema_is_refused(guard_factory):
    harness, _ = guard_factory([tool_call("read_file", {"path": "app.py", "start_line": 1, "end_line": 2}, "call_r")])
    harness.run("read")
    path = sorted(harness.runtime.checkpoints.dir.glob("ckpt-*.json"))[-1]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(StepCodecError):
        harness.runtime.checkpoints.latest_steps()


def test_resume_reports_rolled_back_group_in_the_brief(guard_factory, repo):
    from dataclasses import replace

    from smolagents.guard import TEST_FIX

    profile = replace(TEST_FIX, requires_approval_for_writes=False, allowed_write_globs=("app.py", "lib/*"))
    harness, _ = guard_factory([], task_kind=TaskKind.FIX, profile=profile)
    harness.runtime.state.ops.append(
        WriteOp(
            op_id="op-rb",
            group_id="g0001",
            tool_call_id="call_rb",
            tool_name="apply_patch",
            path="lib/one.py",
            args_digest="digest",
            state=WriteOpState.ROLLED_BACK,
        )
    )
    harness.runtime.checkpoints.save(harness.runtime.state, [], reason="test")

    brief = harness._resume_brief()

    assert "did NOT take effect" in brief
    assert "lib/one.py" in brief


def _messages(step: ActionStep) -> list[dict]:
    return [message.dict() for message in step.to_messages()]


def _run_phase(phase: str, repo: Path, run_id: str) -> dict:
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--phase", phase, "--repo", str(repo), "--run-id", run_id],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    last_line = [line for line in completed.stdout.strip().splitlines() if line.strip()][-1]
    return json.loads(last_line)
