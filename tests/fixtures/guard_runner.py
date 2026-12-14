"""Standalone runner used by the cross-process resume test (C3).

Usage:
    python guard_runner.py --phase start --repo <repo> --run-id <id>
    python guard_runner.py --phase resume --repo <repo> --run-id <id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from smolagents.guard import GuardedHarness, TaskKind
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Model,
)


PATCH = {"path": "app.py", "old_text": "    return a - b", "new_text": "    return a + b"}
DELIVERABLE = {
    "summary": "Fixed add() so that it returns the sum instead of the difference.",
    "changed_files": ["app.py"],
    "test_command": "pytest",
}


def call(name: str, arguments, call_id: str) -> ChatMessage:
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=f"calling {name}",
        tool_calls=[
            ChatMessageToolCall(
                id=call_id,
                type="function",
                function=ChatMessageToolCallFunction(name=name, arguments=arguments),
            )
        ],
    )


class RecordingModel(Model):
    def __init__(self, script):
        super().__init__(model_id="runner-model")
        self.script = list(script)
        self.calls = []

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None, **kwargs):
        self.calls.append(list(messages))
        if not self.script:
            raise RuntimeError("runner model ran out of responses")
        return self.script.pop(0)


def phase_start(repo: Path, runs: Path, run_id: str) -> dict:
    model = RecordingModel([call("apply_patch", PATCH, "call_write")])
    harness = GuardedHarness.create(repo_root=repo, model=model, task_kind=TaskKind.FIX, runs_root=runs, run_id=run_id)
    result = harness.run("fix add()")
    return {
        "status": result.status.value,
        "stop_reason": result.stop_reason.value,
        "pending": [item["approval_id"] for item in result.pending_approvals],
        "file": (repo / "app.py").read_text(encoding="utf-8"),
    }


def phase_resume(repo: Path, runs: Path, run_id: str) -> dict:
    model = RecordingModel(
        [
            call("run_tests", {"target": "all"}, "call_tests"),
            call("final_answer", {"deliverable": DELIVERABLE}, "call_final"),
        ]
    )
    harness = GuardedHarness.load(repo_root=repo, model=model, run_dir=runs / run_id)
    approval_id = harness.runtime.state.approvals[0].approval_id
    harness.approve(approval_id, actor="ci")
    budget_before = harness.runtime.state.budget.steps_used
    result = harness.resume()

    first_prompt = ""
    if model.calls:
        first_prompt = "\n".join(str(message.content) for message in model.calls[0])
    return {
        "success": result.success,
        "status": result.status.value,
        "stop_reason": result.stop_reason.value,
        "steps_used_before_resume": budget_before,
        "steps_used_after_resume": harness.runtime.state.budget.steps_used,
        "first_prompt_has_prior_observation": "REQUIRE_APPROVAL" in first_prompt,
        "committed_paths": sorted({op.path for op in harness.runtime.state.ops if op.state.value == "COMMITTED"}),
        "file": (repo / "app.py").read_text(encoding="utf-8"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["start", "resume"], required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    runs = repo / ".guard-runs"
    if args.phase == "start":
        payload = phase_start(repo, runs, args.run_id)
    else:
        payload = phase_resume(repo, runs, args.run_id)
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
