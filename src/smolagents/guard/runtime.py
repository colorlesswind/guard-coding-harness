"""Shared runtime dependencies handed to the gate, tools and completion checks."""

from __future__ import annotations

from typing import Any, Callable

from ..memory import ActionStep
from .audit import AuditLog
from .checkpoint import CheckpointManager
from .common import now
from .models import Budget, Evidence, RunState, RunStatus, StopReason, TaskKind
from .profiles import HarnessProfile
from .sandbox import Sandbox
from .state_store import StateStore


class GuardRuntime:
    """Owns the mutable run state plus the collaborators that act on it."""

    def __init__(
        self,
        *,
        state: RunState,
        profile: HarnessProfile,
        sandbox: Sandbox,
        store: StateStore,
        audit: AuditLog,
        checkpoints: CheckpointManager,
    ):
        self.state = state
        self.profile = profile
        self.sandbox = sandbox
        self.store = store
        self.audit = audit
        self.checkpoints = checkpoints
        self.tools: dict[str, Any] = {}
        self.stop_reason: StopReason | None = None
        self.stop_detail: str = ""
        self._suspend_hook: Callable[[], None] | None = None

    # -- convenience ---------------------------------------------------
    @property
    def run_id(self) -> str:
        return self.state.run_id

    @property
    def task_kind(self) -> TaskKind:
        return self.state.task_kind

    @property
    def budget(self) -> Budget:
        return self.state.budget

    def set_suspend_hook(self, hook: Callable[[], None]) -> None:
        """Register the callback used to stop the agent loop."""
        self._suspend_hook = hook

    def audit_event(self, event_type: str, tool_call_id: str | None = None, **fields: Any) -> dict:
        return self.audit.append(self.run_id, event_type, tool_call_id, **fields)

    def save_state(self) -> None:
        self.state.updated_at = now()
        self.store.save(self.state)

    def current_fingerprint(self) -> str:
        return self.sandbox.fingerprint()

    def suspend(self, reason: StopReason, detail: str = "") -> None:
        """Ask the agent loop to stop at the next safe boundary."""
        if self.stop_reason is None:
            self.stop_reason = reason
            self.stop_detail = detail
        self.state.stop_reason = self.stop_reason
        self.state.stop_detail = self.stop_detail
        if self._suspend_hook is not None:
            self._suspend_hook()

    # -- evidence ------------------------------------------------------
    def add_evidence(self, evidence: Evidence) -> None:
        self.state.evidence.append(evidence)
        self.audit_event(
            "evidence_recorded",
            tool_call_id=evidence.tool_call_id,
            evidence_id=evidence.evidence_id,
            kind=evidence.kind,
            path=evidence.path,
            fingerprint=evidence.workspace_fingerprint,
        )

    def invalidate_evidence(self, reason: str) -> int:
        count = 0
        for evidence in self.state.evidence:
            if evidence.valid:
                evidence.valid = False
                evidence.invalidated_reason = reason
                count += 1
        if count:
            self.audit_event("evidence_invalidated", reason=reason, count=count)
        return count

    # -- step boundary -------------------------------------------------
    def on_step_end(self, memory_step: ActionStep, agent: Any = None) -> None:
        """Step callback: advance counters, checkpoint, enforce budget (C1/H3)."""
        if not isinstance(memory_step, ActionStep):
            return
        self.state.budget.steps_used += 1
        usage = memory_step.token_usage
        if usage is not None:
            self.state.budget.input_tokens += usage.input_tokens
            self.state.budget.output_tokens += usage.output_tokens
        self.state.updated_at = now()

        steps: list[Any] = []
        if agent is not None and getattr(agent, "memory", None) is not None:
            steps = list(agent.memory.steps)
        try:
            self.checkpoints.save(self.state, steps + [memory_step], reason="step_boundary")
        except Exception as error:  # noqa: BLE001 - a checkpoint failure must not kill the run
            self.audit_event("checkpoint_failed", error=f"{type(error).__name__}: {error}")

        self.audit_event(
            "step_finished",
            step_number=memory_step.step_number,
            error=str(getattr(memory_step, "error", None) or ""),
            steps_used=self.state.budget.steps_used,
            tool_calls_used=self.state.budget.tool_calls_used,
            tokens=self.state.budget.total_tokens,
        )
        self.save_state()

        exhausted, reason = self.state.budget.exhaustion(self.state.started_at)
        if exhausted and self.state.status is RunStatus.RUNNING and self.stop_reason is None:
            self.suspend(StopReason.BUDGET_EXHAUSTED, reason or "budget exhausted")


__all__ = ["GuardRuntime"]
