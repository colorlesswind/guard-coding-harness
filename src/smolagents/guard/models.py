"""Enums and dataclasses shared by the guarded coding harness.

Everything here is plain data: no behaviour beyond ``to_dict``/``from_dict``
round-tripping, so that the state can be persisted and inspected at any time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..memory import ToolCall
from .common import digest_obj, json_safe, new_id, now


class TaskKind(str, Enum):
    """The two repository tasks the harness supports."""

    UNDERSTAND = "understand"
    FIX = "fix"


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    COMPLETED = "COMPLETED"
    STOPPED = "STOPPED"


class StopReason(str, Enum):
    COMPLETED = "COMPLETED"
    MAX_STEPS = "MAX_STEPS"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    MODEL_ERROR = "MODEL_ERROR"
    INTERRUPTED = "INTERRUPTED"
    NOT_STARTED = "NOT_STARTED"


class WriteOpState(str, Enum):
    PREPARED = "PREPARED"
    COMMITTED = "COMMITTED"
    FAILED = "FAILED"
    ROLLED_BACK = "ROLLED_BACK"
    ABORTED = "ABORTED"
    UNKNOWN_RESULT = "UNKNOWN_RESULT"


class Decision(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"


class GroupState(str, Enum):
    OPEN = "OPEN"
    COMMITTED = "COMMITTED"
    ROLLED_BACK = "ROLLED_BACK"
    UNKNOWN = "UNKNOWN"


class ResumeVerdictKind(str, Enum):
    CLEAN = "CLEAN"
    WORKSPACE_CHANGED = "WORKSPACE_CHANGED"
    UNKNOWN_RESULT = "UNKNOWN_RESULT"
    NO_CHECKPOINT = "NO_CHECKPOINT"


@dataclass
class Budget:
    """Hard limits for a run, plus the counters used to enforce them."""

    max_steps: int = 24
    max_tool_calls: int = 80
    max_tokens: int = 300_000
    max_wall_seconds: float = 1800.0
    steps_used: int = 0
    tool_calls_used: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def exhaustion(self, started_at: float) -> tuple[bool, str | None]:
        if self.tool_calls_used >= self.max_tool_calls:
            return True, "max_tool_calls"
        if self.total_tokens >= self.max_tokens:
            return True, "max_tokens"
        if now() - started_at >= self.max_wall_seconds:
            return True, "max_wall_seconds"
        return False, None

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "max_tool_calls": self.max_tool_calls,
            "max_tokens": self.max_tokens,
            "max_wall_seconds": self.max_wall_seconds,
            "steps_used": self.steps_used,
            "tool_calls_used": self.tool_calls_used,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Budget":
        fields = cls().to_dict().keys()
        return cls(**{key: data[key] for key in fields if key in data})


@dataclass
class WriteOp:
    """One planned or completed file mutation."""

    op_id: str
    group_id: str
    tool_call_id: str
    tool_name: str
    path: str
    args_digest: str
    before_hash: str | None = None
    after_hash: str | None = None
    expected_after_hash: str | None = None
    backup_path: str | None = None
    existed_before: bool = True
    state: WriteOpState = WriteOpState.PREPARED
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "group_id": self.group_id,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "path": self.path,
            "args_digest": self.args_digest,
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "expected_after_hash": self.expected_after_hash,
            "backup_path": self.backup_path,
            "existed_before": self.existed_before,
            "state": self.state.value,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WriteOp":
        return cls(
            op_id=data["op_id"],
            group_id=data["group_id"],
            tool_call_id=data["tool_call_id"],
            tool_name=data["tool_name"],
            path=data["path"],
            args_digest=data["args_digest"],
            before_hash=data.get("before_hash"),
            after_hash=data.get("after_hash"),
            expected_after_hash=data.get("expected_after_hash"),
            backup_path=data.get("backup_path"),
            existed_before=data.get("existed_before", True),
            state=WriteOpState(data.get("state", WriteOpState.PREPARED.value)),
            error=data.get("error"),
        )


@dataclass
class Evidence:
    """A verified observation that a completion check may rely on."""

    evidence_id: str
    tool_call_id: str
    kind: str
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    content_digest: str | None = None
    preview: str | None = None
    workspace_fingerprint: str | None = None
    passed: bool | None = None
    exit_code: int | None = None
    valid: bool = True
    invalidated_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "tool_call_id": self.tool_call_id,
            "kind": self.kind,
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "content_digest": self.content_digest,
            "preview": self.preview,
            "workspace_fingerprint": self.workspace_fingerprint,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "valid": self.valid,
            "invalidated_reason": self.invalidated_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Evidence":
        return cls(
            evidence_id=data["evidence_id"],
            tool_call_id=data["tool_call_id"],
            kind=data["kind"],
            path=data.get("path"),
            start_line=data.get("start_line"),
            end_line=data.get("end_line"),
            content_digest=data.get("content_digest"),
            preview=data.get("preview"),
            workspace_fingerprint=data.get("workspace_fingerprint"),
            passed=data.get("passed"),
            exit_code=data.get("exit_code"),
            valid=data.get("valid", True),
            invalidated_reason=data.get("invalidated_reason"),
        )


@dataclass
class Approval:
    """A human decision bound to one concrete tool invocation."""

    approval_id: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    args_digest: str
    group_id: str
    created_at: float = field(default_factory=now)
    granted: bool = False
    granted_by: str | None = None
    consumed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "arguments": json_safe(self.arguments),
            "args_digest": self.args_digest,
            "group_id": self.group_id,
            "created_at": self.created_at,
            "granted": self.granted,
            "granted_by": self.granted_by,
            "consumed": self.consumed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Approval":
        return cls(
            approval_id=data["approval_id"],
            tool_call_id=data["tool_call_id"],
            tool_name=data["tool_name"],
            arguments=data.get("arguments") or {},
            args_digest=data["args_digest"],
            group_id=data["group_id"],
            created_at=data.get("created_at", now()),
            granted=data.get("granted", False),
            granted_by=data.get("granted_by"),
            consumed=data.get("consumed", False),
        )


@dataclass
class RunState:
    """Everything the program knows about a run; safe to persist at any time."""

    run_id: str
    task: str
    task_kind: TaskKind
    budget: Budget = field(default_factory=Budget)
    status: RunStatus = RunStatus.RUNNING
    stop_reason: StopReason = StopReason.NOT_STARTED
    stop_detail: str = ""
    plan: str | None = None
    ops: list[WriteOp] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    approvals: list[Approval] = field(default_factory=list)
    deliverable: dict[str, Any] | None = None
    repeat_counts: dict[str, int] = field(default_factory=dict)
    workspace_fingerprint: str | None = None
    started_at: float = field(default_factory=now)
    updated_at: float = field(default_factory=now)
    acceptance_failures: int = 0
    attempt: int = 1
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "task_kind": self.task_kind.value,
            "budget": self.budget.to_dict(),
            "status": self.status.value,
            "stop_reason": self.stop_reason.value,
            "stop_detail": self.stop_detail,
            "plan": self.plan,
            "ops": [op.to_dict() for op in self.ops],
            "evidence": [ev.to_dict() for ev in self.evidence],
            "approvals": [ap.to_dict() for ap in self.approvals],
            "deliverable": json_safe(self.deliverable) if self.deliverable else None,
            "repeat_counts": dict(self.repeat_counts),
            "workspace_fingerprint": self.workspace_fingerprint,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "acceptance_failures": self.acceptance_failures,
            "attempt": self.attempt,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunState":
        return cls(
            run_id=data["run_id"],
            task=data["task"],
            task_kind=TaskKind(data["task_kind"]),
            budget=Budget.from_dict(data.get("budget") or {}),
            status=RunStatus(data.get("status", RunStatus.RUNNING.value)),
            stop_reason=StopReason(data.get("stop_reason", StopReason.NOT_STARTED.value)),
            stop_detail=data.get("stop_detail", ""),
            plan=data.get("plan"),
            ops=[WriteOp.from_dict(item) for item in data.get("ops") or []],
            evidence=[Evidence.from_dict(item) for item in data.get("evidence") or []],
            approvals=[Approval.from_dict(item) for item in data.get("approvals") or []],
            deliverable=data.get("deliverable"),
            repeat_counts=dict(data.get("repeat_counts") or {}),
            workspace_fingerprint=data.get("workspace_fingerprint"),
            started_at=data.get("started_at", now()),
            updated_at=data.get("updated_at", now()),
            acceptance_failures=data.get("acceptance_failures", 0),
            attempt=data.get("attempt", 1),
            notes=list(data.get("notes") or []),
        )


@dataclass
class GateDecision:
    """Outcome of the gate for a single tool call."""

    decision: Decision
    rule: str
    reason: str
    actor: str = "gate"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "rule": self.rule,
            "reason": self.reason,
            "actor": self.actor,
        }


@dataclass
class ExecResult:
    """Result of invoking one tool handler (or a synthetic skip)."""

    ok: bool
    output: Any = None
    error: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlannedCall:
    """A tool call plus its gate decision and any write bookkeeping."""

    tool_call: ToolCall
    decision: GateDecision
    group_id: str
    write_op: WriteOp | None = None
    approval: Approval | None = None
    resolved_path: str | None = None
    result: ExecResult | None = None
    observation: str | None = None
    rolled_back: bool = False

    @property
    def is_final_answer(self) -> bool:
        return self.tool_call.name == "final_answer"


@dataclass
class ReadResult:
    path: str
    start_line: int
    end_line: int
    total_lines: int
    text: str
    truncated: bool = False


@dataclass
class SearchHit:
    path: str
    line_number: int
    line: str


@dataclass
class SearchResult:
    pattern: str
    hits: list[SearchHit]
    truncated: bool = False


@dataclass
class CommandResult:
    argv: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_seconds: float = 0.0
    truncated: bool = False


@dataclass
class Snapshot:
    path: str
    existed: bool
    before_hash: str | None
    backup_path: str | None


@dataclass
class RestoreResult:
    path: str
    ok: bool
    observed_hash: str | None
    detail: str = ""


@dataclass
class PatchOutcome:
    path: str
    before_hash: str
    after_hash: str
    occurrences: int


@dataclass
class ResumeVerdict:
    kind: ResumeVerdictKind
    detail: str = ""


@dataclass
class HarnessResult:
    """Public result of a run or resume call."""

    run_id: str
    success: bool
    status: RunStatus
    stop_reason: StopReason
    detail: str
    deliverable: dict[str, Any] | None
    pending_approvals: list[dict[str, Any]]
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "success": self.success,
            "status": self.status.value,
            "stop_reason": self.stop_reason.value,
            "detail": self.detail,
            "deliverable": self.deliverable,
            "pending_approvals": self.pending_approvals,
            "run_dir": self.run_dir,
        }


def call_digest(tool_name: str, arguments: Any) -> str:
    """Digest used for repeat detection, approvals and idempotency."""
    return digest_obj({"tool": tool_name, "arguments": arguments})


def make_approval(tool_call: ToolCall, group_id: str) -> Approval:
    return Approval(
        approval_id=new_id("approval"),
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        arguments=json_safe(tool_call.arguments),
        args_digest=call_digest(tool_call.name, tool_call.arguments),
        group_id=group_id,
    )


def make_write_op(tool_call: ToolCall, group_id: str, path: str, snapshot: Snapshot) -> WriteOp:
    return WriteOp(
        op_id=new_id("op"),
        group_id=group_id,
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        path=path,
        args_digest=call_digest(tool_call.name, tool_call.arguments),
        before_hash=snapshot.before_hash,
        backup_path=snapshot.backup_path,
        existed_before=snapshot.existed,
    )
