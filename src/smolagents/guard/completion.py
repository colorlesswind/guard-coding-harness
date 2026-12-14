"""Program-side acceptance checks.

A final answer is only accepted when the program can verify it against recorded
evidence. Rejections are raised as exceptions so the core turns them into a soft
failure: the model sees the reason and may continue.
"""

from __future__ import annotations

import json
from typing import Any

from .models import RunStatus, StopReason, WriteOpState
from .runtime import GuardRuntime
from .sandbox import SandboxError


class CompletionError(Exception):
    """A rejection that the model is expected to react to."""

    def __init__(self, rule: str, reason: str):
        super().__init__(reason)
        self.rule = rule
        self.reason = reason


class CompletionGate:
    """Validates the structured deliverable of a run."""

    __name__ = "completion_check"

    def __init__(self, runtime: GuardRuntime):
        self.runtime = runtime

    # -- entry point ---------------------------------------------------
    def __call__(self, final_answer: Any, memory: Any = None, agent: Any = None) -> bool:
        try:
            deliverable = self._extract(final_answer)
            self._check_common(deliverable)
            self._check_no_partial_state()
            if self.runtime.task_kind.value == "understand":
                self._check_understand(deliverable)
            else:
                self._check_fix(deliverable)
        except CompletionError as error:
            self._reject(error)
            raise
        self._accept(deliverable)
        return True

    # -- shared checks -------------------------------------------------
    @staticmethod
    def _extract(final_answer: Any) -> dict:
        value = final_answer
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError as error:
                raise CompletionError("deliverable_shape", f"final_answer must be a JSON object: {error}") from error
        if not isinstance(value, dict):
            raise CompletionError(
                "deliverable_shape", f"final_answer must be a JSON object, got {type(value).__name__}"
            )
        if "ok" in value and "deliverable" in value:
            value = value["deliverable"]
            if not isinstance(value, dict):
                raise CompletionError("deliverable_shape", "the 'deliverable' field must be a JSON object")
        return value

    def _check_common(self, deliverable: dict) -> None:
        summary = deliverable.get("summary")
        if not isinstance(summary, str) or len(summary.strip()) < 10:
            raise CompletionError(
                "deliverable_shape", "'summary' must be a non-empty string of at least 10 characters"
            )

    def _check_no_partial_state(self) -> None:
        unresolved = [
            op for op in self.runtime.state.ops if op.state in {WriteOpState.PREPARED, WriteOpState.UNKNOWN_RESULT}
        ]
        if unresolved:
            paths = ", ".join(sorted({op.path for op in unresolved}))
            raise CompletionError(
                "partial_state",
                f"the workspace has writes with an unknown result ({paths}); "
                "they must be inspected before the task can be completed",
            )

    # -- code understanding --------------------------------------------
    def _check_understand(self, deliverable: dict) -> None:
        findings = deliverable.get("findings")
        if not isinstance(findings, list) or not findings:
            raise CompletionError("deliverable_shape", "'findings' must be a non-empty list")
        if "unanswered" in deliverable and not isinstance(deliverable["unanswered"], list):
            raise CompletionError("deliverable_shape", "'unanswered' must be a list when present")

        committed = [op for op in self.runtime.state.ops if op.state is WriteOpState.COMMITTED]
        if committed:
            raise CompletionError(
                "read_only_violation",
                "a code understanding run must not modify the repository, but writes were committed",
            )

        start_fingerprint = self.runtime.state.workspace_fingerprint
        current = self.runtime.current_fingerprint()
        if start_fingerprint and current != start_fingerprint:
            raise CompletionError(
                "workspace_changed",
                "the workspace changed during a read-only task; recorded evidence is no longer trustworthy",
            )

        for index, finding in enumerate(findings):
            self._check_finding(index, finding)

    def _check_finding(self, index: int, finding: Any) -> None:
        if not isinstance(finding, dict):
            raise CompletionError("finding_shape", f"findings[{index}] must be an object")
        path = finding.get("path")
        start = finding.get("start_line")
        end = finding.get("end_line")
        claim = finding.get("claim")
        evidence_call_id = finding.get("evidence_call_id")
        if not isinstance(path, str) or not path.strip():
            raise CompletionError("finding_shape", f"findings[{index}].path must be a non-empty string")
        if not isinstance(start, int) or not isinstance(end, int) or start < 1 or end < start:
            raise CompletionError("finding_shape", f"findings[{index}] needs integer start_line <= end_line (>= 1)")
        if not isinstance(claim, str) or len(claim.strip()) < 5:
            raise CompletionError("finding_shape", f"findings[{index}].claim is too short to be verifiable")
        if not isinstance(evidence_call_id, str) or not evidence_call_id:
            raise CompletionError("finding_evidence", f"findings[{index}].evidence_call_id must name a read_file call")

        try:
            rel = self.runtime.sandbox.relative(path)
            target = self.runtime.sandbox.resolve(path)
        except SandboxError as error:
            raise CompletionError(error.rule, f"findings[{index}]: {error.message}") from error
        if not target.is_file():
            raise CompletionError("finding_path", f"findings[{index}]: '{rel}' is not a file")
        total_lines = len(target.read_text(encoding="utf-8").splitlines())
        if end > total_lines:
            raise CompletionError(
                "finding_range",
                f"findings[{index}]: end_line {end} is beyond the end of '{rel}' ({total_lines} lines)",
            )

        matches = [
            evidence
            for evidence in self.runtime.state.evidence
            if evidence.valid
            and evidence.kind == "read"
            and evidence.tool_call_id == evidence_call_id
            and evidence.path == rel
        ]
        if not matches:
            raise CompletionError(
                "finding_evidence",
                f"findings[{index}]: evidence_call_id '{evidence_call_id}' does not match a successful "
                f"read_file call on '{rel}'",
            )
        if not any(
            evidence.start_line is not None
            and evidence.end_line is not None
            and evidence.start_line <= end
            and start <= evidence.end_line
            for evidence in matches
        ):
            raise CompletionError(
                "finding_evidence",
                f"findings[{index}]: the cited read did not cover lines {start}-{end} of '{rel}'",
            )

    # -- test fixing ----------------------------------------------------
    def _check_fix(self, deliverable: dict) -> None:
        changed_files = deliverable.get("changed_files")
        test_command = deliverable.get("test_command")
        if not isinstance(changed_files, list) or not all(isinstance(item, str) for item in changed_files):
            raise CompletionError("deliverable_shape", "'changed_files' must be a list of repo-relative paths")
        if not isinstance(test_command, str) or not test_command.strip():
            raise CompletionError("deliverable_shape", "'test_command' must be a non-empty string")

        committed = sorted({op.path for op in self.runtime.state.ops if op.state is WriteOpState.COMMITTED})
        claimed = sorted({item for item in changed_files})
        if committed != claimed:
            raise CompletionError(
                "changed_files_mismatch",
                f"deliverable claims {claimed} but the recorded writes are {committed}",
            )

        current = self.runtime.current_fingerprint()
        test_runs = [evidence for evidence in self.runtime.state.evidence if evidence.kind == "test_run"]
        for evidence in test_runs:
            if evidence.passed and evidence.workspace_fingerprint != current:
                evidence.valid = False
                evidence.invalidated_reason = "workspace changed after this test run"

        fresh = [
            evidence
            for evidence in test_runs
            if evidence.valid and evidence.passed and evidence.workspace_fingerprint == current
        ]
        if not fresh:
            if test_runs:
                raise CompletionError(
                    "stale_test_evidence",
                    "the recorded test run no longer matches the workspace; run the tests again after your last edit",
                )
            raise CompletionError("missing_test_evidence", "no passing test run has been recorded for this run")

    # -- bookkeeping ---------------------------------------------------
    def _reject(self, error: CompletionError) -> None:
        state = self.runtime.state
        state.acceptance_failures += 1
        self.runtime.audit_event(
            "acceptance_result",
            decision="REJECT",
            rule=error.rule,
            reason=error.reason,
            failures=state.acceptance_failures,
        )
        self.runtime.save_state()
        if state.acceptance_failures >= self.runtime.profile.acceptance_max_failures:
            self.runtime.suspend(
                StopReason.NEEDS_REVIEW,
                f"completion was rejected {state.acceptance_failures} times; last reason: {error.reason}",
            )

    def _accept(self, deliverable: dict) -> None:
        state = self.runtime.state
        state.deliverable = deliverable
        state.status = RunStatus.COMPLETED
        state.stop_reason = StopReason.COMPLETED
        state.workspace_fingerprint = self.runtime.current_fingerprint()
        self.runtime.audit_event("acceptance_result", decision="ACCEPT")
        self.runtime.save_state()


__all__ = ["CompletionError", "CompletionGate"]
