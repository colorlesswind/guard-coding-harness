"""The single entry point for every tool call.

The gate runs in three phases so that parallel execution stays deterministic:

1. ``plan``    - serial: validate, apply rules, reserve budget, snapshot writes
2. ``execute`` - parallel: only calls that were allowed reach a handler
3. ``commit``  - serial: strict write-group commit or rollback, evidence, audit
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Any

from ..memory import ToolCall
from ..tools import validate_tool_arguments
from .common import digest_obj, json_safe, new_id, sha256_bytes, truncate
from .models import (
    Decision,
    Evidence,
    ExecResult,
    GateDecision,
    PlannedCall,
    Snapshot,
    StopReason,
    WriteOpState,
    call_digest,
    make_approval,
    make_write_op,
)
from .runtime import GuardRuntime
from .sandbox import SandboxError


PATH_READ_TOOLS = {"read_file": "path", "list_files": "subdir"}
PATH_WRITE_TOOLS = {"apply_patch": "path", "write_file": "path"}
COMMAND_TOOLS = {"run_tests"}

_TEST_TARGET_RE = re.compile(r"[A-Za-z0-9_./\-]*")


@dataclass
class CallContext:
    """Everything a rule needs about one call, precomputed once."""

    call: ToolCall
    tool: Any
    arguments: Any
    args_digest: str
    group_id: str
    is_write: bool
    rel_path: str | None

    @property
    def repeat_key(self) -> str:
        return f"{self.call.name}:{self.args_digest}"


class GateRule(ABC):
    """One dimension of the policy; returning a decision stops the chain."""

    name = "rule"

    def __init__(self, runtime: GuardRuntime):
        self.runtime = runtime

    @abstractmethod
    def evaluate(self, ctx: CallContext) -> GateDecision | None:
        ...


class ArgumentSchemaRule(GateRule):
    name = "argument_schema"

    def evaluate(self, ctx: CallContext) -> GateDecision | None:
        try:
            validate_tool_arguments(ctx.tool, ctx.arguments)
        except Exception as error:  # noqa: BLE001 - reported to the model verbatim
            return GateDecision(Decision.DENY, self.name, f"{type(error).__name__}: {error}", "gate:schema")
        return None


class TaskKindWriteRule(GateRule):
    name = "task_kind"

    def evaluate(self, ctx: CallContext) -> GateDecision | None:
        if not ctx.is_write or self.runtime.profile.allows_writes:
            return None
        return GateDecision(
            Decision.DENY,
            self.name,
            f"task kind '{self.runtime.task_kind.value}' is read-only; '{ctx.call.name}' may not write",
            "gate:task_kind",
        )


class WriteScopeRule(GateRule):
    name = "write_scope"

    def evaluate(self, ctx: CallContext) -> GateDecision | None:
        if not ctx.is_write:
            return None
        globs = self.runtime.profile.allowed_write_globs
        rel = ctx.rel_path or ""
        if any(fnmatch(rel, pattern) for pattern in globs):
            return None
        return GateDecision(
            Decision.DENY,
            self.name,
            f"'{rel}' is outside the writable scope {list(globs)}",
            "gate:write_scope",
        )


class CommandPolicyRule(GateRule):
    name = "command_policy"

    def evaluate(self, ctx: CallContext) -> GateDecision | None:
        if ctx.call.name not in COMMAND_TOOLS:
            return None
        target = ctx.arguments.get("target", "all") if isinstance(ctx.arguments, dict) else ctx.arguments
        if not isinstance(target, str) or not _TEST_TARGET_RE.fullmatch(target) or ".." in target:
            return GateDecision(
                Decision.DENY,
                self.name,
                f"invalid test target {target!r}; only repo-relative paths are accepted",
                "gate:command_policy",
            )
        return None


class IdempotentWriteRule(GateRule):
    name = "already_applied"

    def evaluate(self, ctx: CallContext) -> GateDecision | None:
        if not ctx.is_write:
            return None
        for op in self.runtime.state.ops:
            if op.args_digest != ctx.args_digest:
                continue
            if op.state is WriteOpState.COMMITTED:
                return GateDecision(
                    Decision.DENY,
                    self.name,
                    f"this exact write to '{op.path}' has already been applied",
                    "gate:already_applied",
                )
            if op.state is WriteOpState.UNKNOWN_RESULT:
                return GateDecision(
                    Decision.DENY,
                    "unknown_write_result",
                    f"a previous attempt to write '{op.path}' has an unknown result; "
                    "it must be inspected before retrying",
                    "gate:unknown_write_result",
                )
        return None


class WriteApprovalRule(GateRule):
    name = "write_approval"

    def evaluate(self, ctx: CallContext) -> GateDecision | None:
        if not ctx.is_write or not self.runtime.profile.requires_approval_for_writes:
            return None
        if any(
            approval.granted and not approval.consumed and approval.args_digest == ctx.args_digest
            for approval in self.runtime.state.approvals
        ):
            return None
        return GateDecision(
            Decision.REQUIRE_APPROVAL,
            self.name,
            f"writing '{ctx.rel_path}' requires explicit human approval",
            "gate:approval",
        )


class ToolGate:
    """Validates, executes and commits tool calls for one step."""

    def __init__(self, runtime: GuardRuntime, *, max_workers: int | None = None):
        self.runtime = runtime
        self.max_workers = max_workers
        self.rules: list[GateRule] = [
            ArgumentSchemaRule(runtime),
            TaskKindWriteRule(runtime),
            WriteScopeRule(runtime),
            CommandPolicyRule(runtime),
            IdempotentWriteRule(runtime),
            WriteApprovalRule(runtime),
        ]

    @property
    def tools(self) -> dict[str, Any]:
        return self.runtime.tools

    # -- phase 1 -------------------------------------------------------
    def plan(self, calls: list[ToolCall], group_id: str) -> list[PlannedCall]:
        planned = [self._analyse(call, group_id) for call in calls]
        self._apply_cross_rules(planned)
        for entry in planned:
            self._register(entry)
        self.runtime.save_state()
        return planned

    def _analyse(self, call: ToolCall, group_id: str) -> PlannedCall:
        tool = self.tools.get(call.name)
        if tool is None:
            return PlannedCall(
                tool_call=call,
                decision=GateDecision(
                    Decision.DENY,
                    "tool_unknown",
                    f"unknown tool {call.name!r}; available: {sorted(self.tools)}",
                    "gate:tool_unknown",
                ),
                group_id=group_id,
            )

        is_write = bool(getattr(tool, "writes", False))
        arguments = call.arguments if call.arguments is not None else {}
        rel_path: str | None = None
        arg_name = PATH_WRITE_TOOLS.get(call.name) or PATH_READ_TOOLS.get(call.name)
        if arg_name is not None:
            raw = arguments.get(arg_name) if isinstance(arguments, dict) else arguments
            if raw in (None, "") and call.name == "list_files":
                raw = "."
            try:
                self.runtime.sandbox.resolve(str(raw), for_write=is_write)
                rel_path = self.runtime.sandbox.relative(str(raw))
            except SandboxError as error:
                return PlannedCall(
                    tool_call=call,
                    decision=GateDecision(Decision.DENY, error.rule, error.message, f"gate:{error.rule}"),
                    group_id=group_id,
                )

        ctx = CallContext(
            call=call,
            tool=tool,
            arguments=arguments,
            args_digest=call_digest(call.name, arguments),
            group_id=group_id,
            is_write=is_write,
            rel_path=rel_path,
        )
        for rule in self.rules:
            decision = rule.evaluate(ctx)
            if decision is not None:
                return PlannedCall(tool_call=call, decision=decision, group_id=group_id, resolved_path=rel_path)
        return PlannedCall(
            tool_call=call,
            decision=GateDecision(Decision.ALLOW, "allow", "all gate checks passed", "gate:allow"),
            group_id=group_id,
            resolved_path=rel_path,
        )

    def _apply_cross_rules(self, planned: list[PlannedCall]) -> None:
        final_answers = [
            entry for entry in planned if entry.is_final_answer and entry.decision.decision is Decision.ALLOW
        ]
        if final_answers and len(planned) > 1:
            for entry in final_answers:
                entry.decision = GateDecision(
                    Decision.DENY,
                    "final_answer_alone",
                    "final_answer must be the only tool call in its step",
                    "gate:final_answer_alone",
                )

        written: dict[str, PlannedCall] = {}
        for entry in planned:
            if entry.decision.decision is not Decision.ALLOW:
                continue
            tool = self.tools.get(entry.tool_call.name)
            if getattr(tool, "writes", False) and entry.resolved_path:
                if entry.resolved_path in written:
                    entry.decision = GateDecision(
                        Decision.DENY,
                        "concurrent_write_conflict",
                        f"another call in this step already writes '{entry.resolved_path}'",
                        "gate:concurrent_write_conflict",
                    )
                else:
                    written[entry.resolved_path] = entry

        for entry in planned:
            if entry.decision.decision is not Decision.ALLOW:
                continue
            tool = self.tools.get(entry.tool_call.name)
            if getattr(tool, "writes", False):
                continue
            if entry.resolved_path and entry.resolved_path in written:
                entry.decision = GateDecision(
                    Decision.DENY,
                    "step_io_conflict",
                    f"reading '{entry.resolved_path}' while this step writes it is not allowed",
                    "gate:step_io_conflict",
                )

    def _register(self, entry: PlannedCall) -> None:
        call = entry.tool_call
        digest = call_digest(call.name, call.arguments)
        self.runtime.audit_event(
            "tool_requested",
            call.id,
            tool_name=call.name,
            args_digest=digest,
            args_preview=truncate(json.dumps(json_safe(call.arguments), ensure_ascii=False), 400)[0],
        )
        if entry.decision.decision is not Decision.DENY:
            self._apply_serial_limits(entry, call, digest)
        self.runtime.audit_event(
            "policy_decision",
            call.id,
            rule=entry.decision.rule,
            decision=entry.decision.decision.value,
            actor=entry.decision.actor,
            reason=entry.decision.reason,
        )
        if entry.decision.decision is Decision.DENY:
            return

        self.runtime.state.budget.tool_calls_used += 1
        key = f"{call.name}:{digest}"
        self.runtime.state.repeat_counts[key] = self.runtime.state.repeat_counts.get(key, 0) + 1

        if entry.decision.decision is Decision.REQUIRE_APPROVAL:
            approval = make_approval(call, entry.group_id)
            self.runtime.state.approvals.append(approval)
            entry.approval = approval
            self.runtime.audit_event(
                "approval_requested",
                call.id,
                approval_id=approval.approval_id,
                tool_name=call.name,
                args_digest=approval.args_digest,
            )
            self.runtime.suspend(
                StopReason.WAITING_APPROVAL,
                f"approval required for {call.name} -> {entry.resolved_path}",
            )
            return

        if entry.resolved_path is not None and bool(getattr(self.tools[call.name], "writes", False)):
            self._prepare_write(entry)

    def _apply_serial_limits(self, entry: PlannedCall, call: ToolCall, digest: str) -> None:
        """Stateful checks that must observe earlier calls in the same step."""
        state = self.runtime.state
        if state.budget.tool_calls_used >= state.budget.max_tool_calls:
            entry.decision = GateDecision(Decision.DENY, "budget", "tool call budget is exhausted", "gate:budget")
            return
        key = f"{call.name}:{digest}"
        count = state.repeat_counts.get(key, 0)
        if count >= self.runtime.profile.max_identical_calls:
            entry.decision = GateDecision(
                Decision.DENY,
                "repeat_action",
                f"identical call {call.name} with the same arguments was already dispatched {count} times",
                "gate:repeat_action",
            )

    def _prepare_write(self, entry: PlannedCall) -> None:
        assert entry.resolved_path is not None
        op_id = new_id("op")
        snapshot = self.runtime.sandbox.snapshot(entry.resolved_path, self.runtime.store.backup_dir, op_id)
        op = make_write_op(entry.tool_call, entry.group_id, entry.resolved_path, snapshot)
        op.op_id = op_id
        entry.write_op = op
        self.runtime.state.ops.append(op)
        self.runtime.audit_event(
            "write_prepared",
            entry.tool_call.id,
            op_id=op_id,
            group_id=entry.group_id,
            path=op.path,
            before_hash=op.before_hash,
            existed_before=op.existed_before,
        )

    # -- phase 2 -------------------------------------------------------
    def execute(self, planned: list[PlannedCall]) -> dict[str, ExecResult]:
        runnable = [entry for entry in planned if entry.decision.decision is Decision.ALLOW]
        results: dict[str, ExecResult] = {}
        if not runnable:
            return results
        if len(runnable) == 1:
            entry = runnable[0]
            results[entry.tool_call.id] = self._invoke(entry)
            return results
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self._invoke, entry): entry for entry in runnable}
            for future in as_completed(futures):
                entry = futures[future]
                results[entry.tool_call.id] = future.result()
        return results

    def _invoke(self, entry: PlannedCall) -> ExecResult:
        tool = self.tools[entry.tool_call.name]
        arguments = entry.tool_call.arguments
        try:
            if isinstance(arguments, dict) or arguments is None:
                output = tool(**(arguments or {}), sanitize_inputs_outputs=True)
            else:
                output = tool(arguments, sanitize_inputs_outputs=True)
        except Exception as error:  # noqa: BLE001 - a handler failure becomes an observation
            return ExecResult(ok=False, error=f"{type(error).__name__}: {error}")

        payload: dict[str, Any] = {}
        if entry.write_op is not None and entry.resolved_path is not None:
            try:
                payload["after_hash"] = sha256_bytes(self.runtime.sandbox.read_bytes(entry.resolved_path))
            except OSError:
                payload["after_hash"] = None
        return ExecResult(ok=True, output=output, payload=payload)

    # -- phase 3 -------------------------------------------------------
    def commit(self, planned: list[PlannedCall], results: dict[str, ExecResult], group_id: str) -> None:
        write_calls = [
            entry for entry in planned if entry.write_op is not None and entry.decision.decision is Decision.ALLOW
        ]
        failures = [entry for entry in write_calls if not (results.get(entry.tool_call.id) or ExecResult(ok=False)).ok]
        rollback = bool(failures)

        if rollback:
            committed = [
                entry for entry in write_calls if (results.get(entry.tool_call.id) or ExecResult(ok=False)).ok
            ]
            for entry in reversed(committed):
                op = entry.write_op
                assert op is not None
                outcome = self.runtime.sandbox.restore(
                    Snapshot(
                        path=op.path,
                        existed=op.existed_before,
                        before_hash=op.before_hash,
                        backup_path=op.backup_path,
                    )
                )
                if outcome.ok:
                    op.state = WriteOpState.ROLLED_BACK
                    entry.rolled_back = True
                    self.runtime.audit_event(
                        "write_rolled_back",
                        entry.tool_call.id,
                        op_id=op.op_id,
                        path=op.path,
                        group_id=group_id,
                    )
                else:
                    op.state = WriteOpState.UNKNOWN_RESULT
                    op.error = outcome.detail
                    self.runtime.audit_event(
                        "write_unknown_result",
                        entry.tool_call.id,
                        op_id=op.op_id,
                        path=op.path,
                        detail=outcome.detail,
                    )
            for entry in failures:
                op = entry.write_op
                assert op is not None
                op.state = WriteOpState.FAILED
                op.error = results[entry.tool_call.id].error
                self.runtime.audit_event(
                    "write_failed",
                    entry.tool_call.id,
                    op_id=op.op_id,
                    path=op.path,
                    error=op.error,
                )
            self.runtime.audit_event(
                "write_group_rolled_back",
                group_id=group_id,
                failed=len(failures),
                rolled_back=len([entry for entry in write_calls if entry.rolled_back]),
            )

        fingerprint = self.runtime.current_fingerprint()

        for entry in planned:
            self._finalise_observation(entry, results, rollback)
            if entry.decision.decision is not Decision.ALLOW:
                continue
            if entry.result is None or not entry.result.ok:
                self.runtime.audit_event(
                    "tool_failed",
                    entry.tool_call.id,
                    tool_name=entry.tool_call.name,
                    error=(entry.result.error if entry.result else "not executed"),
                )
                continue
            if entry.write_op is not None:
                if rollback:
                    # the write was undone above; its state and audit trail are final
                    continue
                entry.write_op.state = WriteOpState.COMMITTED
                entry.write_op.after_hash = entry.result.payload.get("after_hash")
                self.runtime.audit_event(
                    "write_committed",
                    entry.tool_call.id,
                    op_id=entry.write_op.op_id,
                    path=entry.write_op.path,
                    before_hash=entry.write_op.before_hash,
                    after_hash=entry.write_op.after_hash,
                    group_id=group_id,
                )
                self.runtime.audit_event("tool_finished", entry.tool_call.id, tool_name=entry.tool_call.name)
            else:
                self._record_evidence(entry, fingerprint)
                self.runtime.audit_event("tool_finished", entry.tool_call.id, tool_name=entry.tool_call.name)

        for entry in planned:
            if entry.approval is not None and entry.decision.decision is Decision.ALLOW:
                entry.approval.consumed = True
                self.runtime.audit_event(
                    "approval_consumed",
                    entry.tool_call.id,
                    approval_id=entry.approval.approval_id,
                )

        self.runtime.save_state()

    def _finalise_observation(self, entry: PlannedCall, results: dict[str, ExecResult], rollback: bool) -> None:
        if entry.decision.decision is Decision.DENY:
            entry.observation = self._deny_observation(entry)
            return
        if entry.decision.decision is Decision.REQUIRE_APPROVAL:
            entry.observation = self._approval_observation(entry)
            return

        result = results.get(entry.tool_call.id) or ExecResult(ok=False, error="call was not executed")
        entry.result = result

        if entry.write_op is not None and rollback:
            op_state = entry.write_op.state
            if op_state is WriteOpState.ROLLED_BACK:
                decision = "ROLLED_BACK"
                reason = (
                    "the write group was aborted because another write in the same step failed; "
                    f"'{entry.write_op.path}' was rolled back to its previous content"
                )
            elif op_state is WriteOpState.UNKNOWN_RESULT:
                decision = "UNKNOWN_RESULT"
                reason = (
                    "the write group was aborted, but this file could not be restored automatically; "
                    f"inspect '{entry.write_op.path}' before continuing"
                )
            else:
                decision = "FAILED"
                reason = (
                    f"this write to '{entry.write_op.path}' failed, so the whole write group of this step was aborted"
                )
            entry.observation = json.dumps(
                {
                    "ok": False,
                    "tool_call_id": entry.tool_call.id,
                    "group_id": entry.group_id,
                    "path": entry.write_op.path,
                    "decision": decision,
                    "rolled_back": op_state is WriteOpState.ROLLED_BACK,
                    "unknown_result": op_state is WriteOpState.UNKNOWN_RESULT,
                    "reason": reason,
                    "error": entry.write_op.error,
                },
                ensure_ascii=False,
            )
            return

        if result.ok:
            entry.observation = str(result.output)
        else:
            entry.observation = json.dumps(
                {
                    "ok": False,
                    "tool_call_id": entry.tool_call.id,
                    "decision": "EXECUTION_ERROR",
                    "error": result.error,
                    "hint": "fix the arguments or choose another approach",
                },
                ensure_ascii=False,
            )

    def _deny_observation(self, entry: PlannedCall) -> str:
        budget = self.runtime.state.budget
        return json.dumps(
            {
                "ok": False,
                "tool_call_id": entry.tool_call.id,
                "decision": Decision.DENY.value,
                "rule": entry.decision.rule,
                "actor": entry.decision.actor,
                "reason": entry.decision.reason,
                "hint": "adjust the call and try again",
                "remaining": {
                    "tool_calls": max(0, budget.max_tool_calls - budget.tool_calls_used),
                    "steps": max(0, budget.max_steps - budget.steps_used),
                },
            },
            ensure_ascii=False,
        )

    def _approval_observation(self, entry: PlannedCall) -> str:
        return json.dumps(
            {
                "ok": False,
                "tool_call_id": entry.tool_call.id,
                "decision": Decision.REQUIRE_APPROVAL.value,
                "rule": entry.decision.rule,
                "approval_id": entry.approval.approval_id if entry.approval else None,
                "reason": entry.decision.reason,
                "hint": "the run is paused; a human must approve before the call is executed",
            },
            ensure_ascii=False,
        )

    # -- evidence ------------------------------------------------------
    def _record_evidence(self, entry: PlannedCall, fingerprint: str) -> None:
        payload = self._parse_output(entry)
        if payload is None:
            return
        name = entry.tool_call.name
        if name == "read_file":
            evidence = Evidence(
                evidence_id=new_id("ev"),
                tool_call_id=entry.tool_call.id,
                kind="read",
                path=payload.get("path"),
                start_line=payload.get("start_line"),
                end_line=payload.get("end_line"),
                content_digest=digest_obj(payload.get("text")),
                preview=truncate(str(payload.get("text") or ""), 200)[0],
                workspace_fingerprint=fingerprint,
            )
        elif name == "run_tests":
            exit_code = payload.get("exit_code")
            evidence = Evidence(
                evidence_id=new_id("ev"),
                tool_call_id=entry.tool_call.id,
                kind="test_run",
                path=payload.get("target") or "all",
                exit_code=exit_code,
                passed=exit_code == 0 and not payload.get("timed_out"),
                content_digest=digest_obj(payload),
                preview=truncate(str(payload.get("stdout_tail") or ""), 200)[0],
                workspace_fingerprint=fingerprint,
            )
        elif name == "search_text":
            evidence = Evidence(
                evidence_id=new_id("ev"),
                tool_call_id=entry.tool_call.id,
                kind="search",
                content_digest=digest_obj(payload),
                workspace_fingerprint=fingerprint,
            )
        else:
            return
        self.runtime.add_evidence(evidence)

    @staticmethod
    def _parse_output(entry: PlannedCall) -> dict | None:
        if entry.result is None or not entry.result.ok:
            return None
        try:
            parsed = json.loads(str(entry.result.output))
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None

    # -- approved replay (D3) ------------------------------------------
    def run_approved(self, call: ToolCall, approval) -> list[PlannedCall]:
        """Execute an already approved call exactly once, without the model."""
        tool = self.tools.get(call.name)
        if tool is None:
            return []
        is_write = bool(getattr(tool, "writes", False))
        arguments = call.arguments if call.arguments is not None else {}
        rel_path = None
        arg_name = PATH_WRITE_TOOLS.get(call.name) or PATH_READ_TOOLS.get(call.name)
        if arg_name is not None:
            raw = arguments.get(arg_name) if isinstance(arguments, dict) else arguments
            rel_path = self.runtime.sandbox.relative(str(raw))

        entry = PlannedCall(
            tool_call=call,
            decision=GateDecision(
                Decision.ALLOW,
                "approval",
                f"approved by {approval.granted_by or 'human'}",
                "human:approval",
            ),
            group_id=approval.group_id,
            resolved_path=rel_path,
        )
        if is_write:
            self._prepare_write(entry)
        approval.consumed = True
        self.runtime.audit_event(
            "policy_decision",
            call.id,
            rule=entry.decision.rule,
            decision=entry.decision.decision.value,
            actor=entry.decision.actor,
            reason=entry.decision.reason,
        )
        self.runtime.audit_event(
            "approval_executed",
            call.id,
            approval_id=approval.approval_id,
            tool_name=call.name,
        )
        results = self.execute([entry])
        self.commit([entry], results, approval.group_id)
        return [entry]


__all__ = ["CallContext", "GateRule", "ToolGate"]
