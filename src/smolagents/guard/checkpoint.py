"""Checkpoints and the step codec used to rebuild agent memory.

``model_input_messages`` is intentionally not persisted: ``to_messages`` only
reads ``model_output``/``tool_calls``/``observations``/``error``, so restoring
those four fields reproduces the exact prompt the model would have seen.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..memory import ActionStep, FinalAnswerStep, MemoryStep, PlanningStep, SystemPromptStep, TaskStep, ToolCall
from ..monitoring import AgentLogger, LogLevel, Timing, TokenUsage
from ..utils import AgentError
from .common import json_safe, new_id, now
from .models import ResumeVerdict, ResumeVerdictKind, RunState, WriteOpState


class StepCodecError(Exception):
    """Raised when persisted steps cannot be reconstructed safely."""


class StepCodec:
    """Encodes memory steps into JSON and back."""

    SCHEMA_VERSION = 1

    def __init__(self, logger: AgentLogger | None = None):
        self.logger = logger or AgentLogger(level=LogLevel.OFF)

    # -- encode --------------------------------------------------------
    def encode(self, steps: list[MemoryStep]) -> list[dict]:
        return [self._encode_step(step) for step in steps]

    def _encode_step(self, step: MemoryStep) -> dict:
        if isinstance(step, SystemPromptStep):
            return {"kind": "system_prompt", "system_prompt": step.system_prompt}
        if isinstance(step, TaskStep):
            if step.task_images:
                raise StepCodecError("image-bearing task steps are not supported by the harness")
            return {"kind": "task", "task": step.task}
        if isinstance(step, PlanningStep):
            return {
                "kind": "planning",
                "plan": step.plan,
                "timing": self._encode_timing(step.timing),
                "token_usage": self._encode_tokens(step.token_usage),
            }
        if isinstance(step, ActionStep):
            if step.observations_images:
                raise StepCodecError("image-bearing observations are not supported by the harness")
            return {
                "kind": "action",
                "step_number": step.step_number,
                "model_output": json_safe(step.model_output),
                "tool_calls": [
                    {"name": call.name, "arguments": json_safe(call.arguments), "id": call.id}
                    for call in step.tool_calls or []
                ],
                "observations": step.observations,
                "error": (
                    {"type": type(step.error).__name__, "message": getattr(step.error, "message", str(step.error))}
                    if step.error is not None
                    else None
                ),
                "timing": self._encode_timing(step.timing),
                "token_usage": self._encode_tokens(step.token_usage),
                "is_final_answer": step.is_final_answer,
            }
        if isinstance(step, FinalAnswerStep):
            return {"kind": "final_answer", "output": json_safe(step.output)}
        raise StepCodecError(f"unsupported memory step: {type(step).__name__}")

    @staticmethod
    def _encode_timing(timing: Timing | None) -> dict | None:
        if timing is None:
            return None
        return {"start_time": timing.start_time, "end_time": timing.end_time}

    @staticmethod
    def _encode_tokens(usage: TokenUsage | None) -> dict | None:
        if usage is None:
            return None
        return {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}

    # -- decode --------------------------------------------------------
    def decode(self, payload: list[dict], logger: AgentLogger | None = None) -> list[MemoryStep]:
        active_logger = logger or self.logger
        steps: list[MemoryStep] = []
        for item in payload:
            steps.append(self._decode_step(item, active_logger))
        return steps

    def _decode_step(self, item: dict, logger: AgentLogger) -> MemoryStep:
        kind = item.get("kind")
        if kind == "system_prompt":
            return SystemPromptStep(system_prompt=item["system_prompt"])
        if kind == "task":
            return TaskStep(task=item["task"])
        if kind == "planning":
            return PlanningStep(
                model_input_messages=[],
                model_output_message=self._empty_message(),
                plan=item["plan"],
                timing=self._decode_timing(item.get("timing")),
                token_usage=self._decode_tokens(item.get("token_usage")),
            )
        if kind == "action":
            return ActionStep(
                step_number=item.get("step_number", 0),
                timing=self._decode_timing(item.get("timing")),
                model_output=item.get("model_output"),
                tool_calls=[
                    ToolCall(name=call["name"], arguments=call.get("arguments"), id=call["id"])
                    for call in item.get("tool_calls") or []
                ]
                or None,
                observations=item.get("observations"),
                error=self._decode_error(item.get("error"), logger),
                token_usage=self._decode_tokens(item.get("token_usage")),
                is_final_answer=item.get("is_final_answer", False),
            )
        if kind == "final_answer":
            return FinalAnswerStep(output=item.get("output"))
        raise StepCodecError(f"unknown step kind in checkpoint: {kind!r}")

    @staticmethod
    def _empty_message():
        from ..models import ChatMessage, MessageRole

        return ChatMessage(role=MessageRole.ASSISTANT, content=[{"type": "text", "text": ""}])

    @staticmethod
    def _decode_timing(data: dict | None) -> Timing:
        if not data:
            return Timing(start_time=0.0, end_time=0.0)
        return Timing(start_time=data.get("start_time", 0.0), end_time=data.get("end_time", 0.0))

    @staticmethod
    def _decode_tokens(data: dict | None) -> TokenUsage | None:
        if not data:
            return None
        return TokenUsage(input_tokens=data.get("input_tokens", 0), output_tokens=data.get("output_tokens", 0))

    @staticmethod
    def _decode_error(data: dict | None, logger: AgentLogger) -> AgentError | None:
        if not data:
            return None
        from .. import utils as smol_utils

        error_cls = getattr(smol_utils, data.get("type", "AgentError"), AgentError)
        return error_cls(data.get("message", ""), logger)


class CheckpointManager:
    """Writes one checkpoint file per safe boundary and classifies resumes."""

    def __init__(self, run_dir: str | Path, codec: StepCodec | None = None):
        self.dir = Path(run_dir) / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.codec = codec or StepCodec()

    def _paths(self) -> list[Path]:
        return sorted(self.dir.glob("ckpt-*.json"))

    def _next_seq(self) -> int:
        existing = self._paths()
        if not existing:
            return 1
        try:
            return int(existing[-1].stem.split("-")[-1]) + 1
        except ValueError:
            return len(existing) + 1

    def save(self, state: RunState, steps: list[MemoryStep], reason: str = "step_boundary") -> dict:
        payload = {
            "schema_version": self.codec.SCHEMA_VERSION,
            "checkpoint_id": new_id("ckpt"),
            "seq": self._next_seq(),
            "reason": reason,
            "created_at": now(),
            "workspace_fingerprint": state.workspace_fingerprint,
            "plan": state.plan,
            "budget": state.budget.to_dict(),
            "pending_approvals": [
                approval.to_dict() for approval in state.approvals if not approval.granted and not approval.consumed
            ],
            "state": state.to_dict(),
            "steps": self.codec.encode(steps),
        }
        path = self.dir / f"ckpt-{payload['seq']:04d}.json"
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        return payload

    def latest_payload(self) -> dict | None:
        paths = self._paths()
        if not paths:
            return None
        return json.loads(paths[-1].read_text(encoding="utf-8"))

    def latest_steps(self, logger: AgentLogger | None = None) -> list[MemoryStep]:
        payload = self.latest_payload()
        if payload is None:
            return []
        self._assert_schema(payload)
        return self.codec.decode(payload.get("steps") or [], logger)

    def _assert_schema(self, payload: dict) -> None:
        version = payload.get("schema_version")
        if version != self.codec.SCHEMA_VERSION:
            raise StepCodecError(
                f"checkpoint schema version {version!r} is not supported (expected {self.codec.SCHEMA_VERSION})"
            )

    def classify_resume(self, state: RunState, current_fingerprint: str) -> ResumeVerdict:
        if self.latest_payload() is None:
            return ResumeVerdict(ResumeVerdictKind.NO_CHECKPOINT, "no checkpoint was written for this run")
        pending = [op for op in state.ops if op.state in {WriteOpState.PREPARED, WriteOpState.UNKNOWN_RESULT}]
        if pending:
            paths = ", ".join(sorted({op.path for op in pending}))
            return ResumeVerdict(
                ResumeVerdictKind.UNKNOWN_RESULT,
                f"write result unknown for: {paths}; refusing to replay automatically",
            )
        if state.workspace_fingerprint and current_fingerprint != state.workspace_fingerprint:
            return ResumeVerdict(
                ResumeVerdictKind.WORKSPACE_CHANGED,
                "workspace content changed since the last checkpoint; evidence and approvals are stale",
            )
        return ResumeVerdict(ResumeVerdictKind.CLEAN)


__all__ = [
    "CheckpointManager",
    "StepCodec",
    "StepCodecError",
]
