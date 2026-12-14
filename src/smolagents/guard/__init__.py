"""Guarded coding harness layered on top of ``ToolCallingAgent``.

The model keeps deciding; the program owns the gate, the execution boundary, the
state, the audit trail, recovery and the final acceptance check.
"""

from .audit import AuditLog
from .checkpoint import CheckpointManager, StepCodec, StepCodecError
from .completion import CompletionError, CompletionGate
from .gate import CallContext, GateRule, ToolGate
from .harness import GuardedHarness, GuardedToolCallingAgent
from .models import (
    Approval,
    Budget,
    Decision,
    Evidence,
    ExecResult,
    GateDecision,
    HarnessResult,
    PlannedCall,
    ResumeVerdict,
    ResumeVerdictKind,
    RunState,
    RunStatus,
    StopReason,
    TaskKind,
    WriteOp,
    WriteOpState,
)
from .profiles import CODE_UNDERSTANDING, TEST_FIX, HarnessProfile, profile_for
from .runtime import GuardRuntime
from .sandbox import CommandNotAllowed, LocalSandbox, PathEscape, Sandbox, SandboxError, SensitivePath
from .state_store import StateStore


__all__ = [
    "AuditLog",
    "Approval",
    "Budget",
    "CODE_UNDERSTANDING",
    "CallContext",
    "CheckpointManager",
    "CommandNotAllowed",
    "CompletionError",
    "CompletionGate",
    "Decision",
    "Evidence",
    "ExecResult",
    "GateDecision",
    "GateRule",
    "GuardRuntime",
    "GuardedHarness",
    "GuardedToolCallingAgent",
    "HarnessProfile",
    "HarnessResult",
    "LocalSandbox",
    "PathEscape",
    "PlannedCall",
    "ResumeVerdict",
    "ResumeVerdictKind",
    "RunState",
    "RunStatus",
    "Sandbox",
    "SandboxError",
    "SensitivePath",
    "StateStore",
    "StepCodec",
    "StepCodecError",
    "StopReason",
    "TEST_FIX",
    "TaskKind",
    "ToolGate",
    "WriteOp",
    "WriteOpState",
    "profile_for",
]
