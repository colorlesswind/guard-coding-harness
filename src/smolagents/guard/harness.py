"""The harness: one run entry point, plus resume, approve and status."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Generator

from ..agents import ToolCallingAgent, ToolOutput
from ..memory import ActionStep, SystemPromptStep, ToolCall
from ..models import Model
from ..utils import AgentError
from .audit import AuditLog
from .checkpoint import CheckpointManager, StepCodecError
from .common import new_id, truncate
from .completion import CompletionGate
from .gate import ToolGate
from .models import (
    Decision,
    HarnessResult,
    ResumeVerdictKind,
    RunStatus,
    StopReason,
    TaskKind,
    WriteOpState,
)
from .profiles import HarnessProfile, profile_for
from .runtime import GuardRuntime
from .sandbox import LocalSandbox, Sandbox
from .state_store import StateStore
from .tools import build_tools


class _HarnessStop(Exception):
    """Raised internally to leave the core loop with an explicit stop reason."""

    def __init__(self, reason: StopReason, detail: str = ""):
        super().__init__(detail or reason.value)
        self.reason = reason
        self.detail = detail


class GuardedToolCallingAgent(ToolCallingAgent):
    """``ToolCallingAgent`` that routes every tool call through the gate."""

    def __init__(self, runtime: GuardRuntime, gate: ToolGate, **kwargs: Any):
        super().__init__(**kwargs)
        self.runtime = runtime
        self.gate = gate
        self.harness_step_index = 0
        self.runtime.set_suspend_hook(self._request_stop)

    def _request_stop(self) -> None:
        self.interrupt_switch = True

    def process_tool_calls(
        self, chat_message: Any, memory_step: ActionStep
    ) -> Generator[ToolCall | ToolOutput, None, None]:
        calls = [
            ToolCall(name=call.function.name, arguments=call.function.arguments, id=call.id)
            for call in (chat_message.tool_calls or [])
        ]
        for call in calls:
            yield call

        self.harness_step_index += 1
        group_id = f"g{self.harness_step_index:04d}"
        planned = self.gate.plan(calls, group_id)
        results = self.gate.execute(planned)
        self.gate.commit(planned, results, group_id)

        for entry in planned:
            succeeded = entry.result is not None and entry.result.ok
            yield ToolOutput(
                id=entry.tool_call.id,
                output=entry.result.output if succeeded else (entry.observation or ""),
                is_final_answer=entry.is_final_answer and entry.decision.decision is Decision.ALLOW,
                observation=entry.observation or "",
                tool_call=entry.tool_call,
            )

        memory_step.tool_calls = calls
        memory_step.observations = "\n".join(entry.observation or "" for entry in planned)

    def _handle_max_steps_reached(self, task: str) -> Any:
        detail = f"reached the {self.max_steps} step limit without an accepted final answer"
        self.runtime.suspend(StopReason.MAX_STEPS, detail)
        raise _HarnessStop(StopReason.MAX_STEPS, detail)


class GuardedHarness:
    """Assembles the agent, gate, sandbox, state, checkpoints and audit."""

    def __init__(
        self,
        *,
        runtime: GuardRuntime,
        gate: ToolGate,
        completion: CompletionGate,
        model: Model,
        profile: HarnessProfile,
    ):
        self.runtime = runtime
        self.gate = gate
        self.completion = completion
        self.model = model
        self.profile = profile
        self.agent: GuardedToolCallingAgent | None = None

    # -- construction ---------------------------------------------------
    @classmethod
    def create(
        cls,
        *,
        repo_root: str | Path,
        model: Model,
        task_kind: TaskKind = TaskKind.UNDERSTAND,
        runs_root: str | Path | None = None,
        profile: HarnessProfile | None = None,
        budget: Any = None,
        run_id: str | None = None,
        max_workers: int | None = None,
        sandbox: Sandbox | None = None,
    ) -> "GuardedHarness":
        active_profile = profile or profile_for(task_kind)
        if budget is not None:
            active_profile = replace(active_profile, budget=budget)

        active_sandbox = sandbox or LocalSandbox(repo_root, allowed_commands=active_profile.allowed_commands)
        root = Path(runs_root) if runs_root else Path(repo_root) / ".guard-runs"
        active_run_id = run_id or new_id("run")

        store = StateStore(root, active_run_id)
        fingerprint = active_sandbox.fingerprint()
        state = store.create(
            task="",
            task_kind=active_profile.task_kind,
            budget=active_profile.budget,
            workspace_fingerprint=fingerprint,
        )
        audit = AuditLog(store.audit_path)
        checkpoints = CheckpointManager(store.run_dir)
        runtime = GuardRuntime(
            state=state,
            profile=active_profile,
            sandbox=active_sandbox,
            store=store,
            audit=audit,
            checkpoints=checkpoints,
        )
        gate = ToolGate(runtime, max_workers=max_workers)
        harness = cls(
            runtime=runtime,
            gate=gate,
            completion=CompletionGate(runtime),
            model=model,
            profile=active_profile,
        )
        harness.agent = harness._build_agent()
        return harness

    @classmethod
    def load(
        cls,
        *,
        repo_root: str | Path,
        model: Model,
        run_dir: str | Path,
        max_workers: int | None = None,
    ) -> "GuardedHarness":
        """Reattach to an existing run directory in a new process."""
        run_dir = Path(run_dir).resolve()
        store = StateStore(run_dir.parent, run_dir.name)
        state = store.load()
        profile = profile_for(state.task_kind)
        sandbox = LocalSandbox(repo_root, allowed_commands=profile.allowed_commands)
        audit = AuditLog(store.audit_path)
        checkpoints = CheckpointManager(store.run_dir)
        runtime = GuardRuntime(
            state=state,
            profile=profile,
            sandbox=sandbox,
            store=store,
            audit=audit,
            checkpoints=checkpoints,
        )
        gate = ToolGate(runtime, max_workers=max_workers)
        harness = cls(
            runtime=runtime,
            gate=gate,
            completion=CompletionGate(runtime),
            model=model,
            profile=profile,
        )
        harness.agent = harness._build_agent()
        return harness

    def _build_agent(self) -> GuardedToolCallingAgent:
        tools = build_tools(self.runtime, self.profile)
        self.runtime.tools = {tool.name: tool for tool in tools}
        return GuardedToolCallingAgent(
            runtime=self.runtime,
            gate=self.gate,
            tools=tools,
            model=self.model,
            instructions=self.profile.instructions,
            max_steps=self.runtime.state.budget.max_steps,
            final_answer_checks=[self.completion],
            step_callbacks={ActionStep: self.runtime.on_step_end},
        )

    # -- public API ------------------------------------------------------
    def run(self, task: str) -> HarnessResult:
        state = self.runtime.state
        state.task = task
        state.status = RunStatus.RUNNING
        state.stop_reason = StopReason.NOT_STARTED
        state.stop_detail = ""
        state.workspace_fingerprint = self.runtime.current_fingerprint()
        self.runtime.stop_reason = None
        self.runtime.stop_detail = ""
        self.runtime.audit_event(
            "run_started",
            task_kind=state.task_kind.value,
            task_preview=truncate(task, 400)[0],
        )
        self.runtime.save_state()
        assert self.agent is not None
        return self._drive(lambda: self.agent.run(task, reset=True))

    def resume(self, run_id: str | None = None) -> HarnessResult:
        if run_id is not None and run_id != self.runtime.run_id:
            raise ValueError(f"this harness is bound to run {self.runtime.run_id!r}, not {run_id!r}")
        state = self.runtime.state
        fingerprint = self.runtime.current_fingerprint()
        verdict = self.runtime.checkpoints.classify_resume(state, fingerprint)
        self.runtime.audit_event("resume_requested", verdict=verdict.kind.value, detail=verdict.detail)
        if verdict.kind is ResumeVerdictKind.NO_CHECKPOINT:
            return self._finish(StopReason.MODEL_ERROR, f"cannot resume: {verdict.detail}")
        if verdict.kind is not ResumeVerdictKind.CLEAN:
            state.notes.append(verdict.detail)
            return self._finish(StopReason.NEEDS_REVIEW, verdict.detail)

        agent = self._build_agent()
        self.agent = agent
        agent.memory.system_prompt = SystemPromptStep(system_prompt=agent.system_prompt)
        try:
            agent.memory.steps = self.runtime.checkpoints.latest_steps(agent.logger)
        except StepCodecError as error:
            return self._finish(StopReason.NEEDS_REVIEW, f"cannot restore memory: {error}")
        agent.monitor.total_input_token_count = state.budget.input_tokens
        agent.monitor.total_output_token_count = state.budget.output_tokens

        self._replay_approved()
        remaining = max(1, state.budget.max_steps - state.budget.steps_used)
        brief = self._resume_brief()
        state.status = RunStatus.RUNNING
        self.runtime.stop_reason = None
        self.runtime.stop_detail = ""
        self.runtime.audit_event(
            "run_resumed",
            restored_steps=len(agent.memory.steps),
            remaining_steps=remaining,
        )
        self.runtime.save_state()
        return self._drive(lambda: agent.run(brief, reset=False, max_steps=remaining))

    def approve(self, approval_id: str, actor: str = "human") -> dict:
        for approval in self.runtime.state.approvals:
            if approval.approval_id != approval_id:
                continue
            if approval.consumed:
                raise ValueError(f"approval {approval_id!r} was already consumed")
            approval.granted = True
            approval.granted_by = actor
            self.runtime.audit_event(
                "approval_granted",
                approval.tool_call_id,
                approval_id=approval_id,
                actor=actor,
            )
            self.runtime.save_state()
            return approval.to_dict()
        raise KeyError(f"unknown approval: {approval_id!r}")

    def status(self) -> dict:
        return self.runtime.state.to_dict()

    @property
    def run_dir(self) -> Path:
        return self.runtime.store.run_dir

    # -- internals -------------------------------------------------------
    def _drive(self, runner: Callable[[], Any]) -> HarnessResult:
        state = self.runtime.state
        try:
            runner()
        except _HarnessStop as stop:
            return self._finish(stop.reason, stop.detail)
        except AgentError as error:
            reason = self.runtime.stop_reason or StopReason.MODEL_ERROR
            return self._finish(reason, self.runtime.stop_detail or str(error))
        except Exception as error:  # noqa: BLE001 - a crash must still persist a reason
            return self._finish(StopReason.MODEL_ERROR, f"{type(error).__name__}: {error}")
        if state.status is RunStatus.COMPLETED:
            return self._finish(StopReason.COMPLETED, "completed")
        return self._finish(StopReason.INTERRUPTED, "the agent stopped without an accepted final answer")

    def _replay_approved(self) -> None:
        for approval in list(self.runtime.state.approvals):
            if not approval.granted or approval.consumed:
                continue
            call = ToolCall(
                name=approval.tool_name,
                arguments=approval.arguments,
                id=approval.tool_call_id,
            )
            self.gate.run_approved(call, approval)

    def _resume_brief(self) -> str:
        state = self.runtime.state
        budget = state.budget
        lines = ["Resume the interrupted run. Do not repeat work that is already recorded."]
        lines.append(
            f"Progress: {budget.steps_used} steps and {budget.tool_calls_used} tool calls used; "
            f"{max(0, budget.max_steps - budget.steps_used)} steps remain."
        )
        committed = sorted({op.path for op in state.ops if op.state is WriteOpState.COMMITTED})
        if committed:
            lines.append("Writes already applied: " + ", ".join(committed))
        rolled_back = sorted({op.path for op in state.ops if op.state is WriteOpState.ROLLED_BACK})
        if rolled_back:
            lines.append(
                "A previous write group was rolled back and did NOT take effect for: " + ", ".join(rolled_back)
            )
        test_runs = [evidence for evidence in state.evidence if evidence.kind == "test_run"]
        if test_runs:
            summary = ", ".join(
                f"{'pass' if evidence.passed else 'fail'}@{evidence.path}" for evidence in test_runs[-3:]
            )
            lines.append("Recorded test runs: " + summary)
        if state.evidence:
            lines.append(f"Verified evidence records available: {len(state.evidence)}.")
        lines.append("Continue the task from here, then deliver final_answer.")
        return "\n".join(lines)

    def _finish(self, reason: StopReason, detail: str) -> HarnessResult:
        state = self.runtime.state
        status_by_reason = {
            StopReason.COMPLETED: RunStatus.COMPLETED,
            StopReason.WAITING_APPROVAL: RunStatus.WAITING_APPROVAL,
            StopReason.NEEDS_REVIEW: RunStatus.NEEDS_REVIEW,
        }
        status = status_by_reason.get(reason, RunStatus.STOPPED)
        state.status = status
        state.stop_reason = reason
        state.stop_detail = detail
        if reason is not StopReason.NEEDS_REVIEW:
            state.workspace_fingerprint = self.runtime.current_fingerprint()

        pending = [
            approval.to_dict() for approval in state.approvals if not approval.granted and not approval.consumed
        ]
        success = status is RunStatus.COMPLETED and state.deliverable is not None
        self.runtime.audit_event(
            "run_finished",
            status=status.value,
            stop_reason=reason.value,
            success=success,
            detail=truncate(detail, 500)[0],
        )
        self.runtime.save_state()
        return HarnessResult(
            run_id=state.run_id,
            success=success,
            status=status,
            stop_reason=reason,
            detail=detail,
            deliverable=state.deliverable,
            pending_approvals=pending,
            run_dir=str(self.runtime.store.run_dir),
        )


__all__ = ["GuardedHarness", "GuardedToolCallingAgent"]
