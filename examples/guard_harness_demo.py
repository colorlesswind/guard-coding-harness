"""
Guarded coding harness demo.

Runs two deterministic scenarios against a throwaway repository, using a
scripted model so that no API key is required:

1. ``understand``: read-only analysis, verified against recorded evidence
2. ``fix``: a write that needs human approval, then a resume that executes it
   exactly once and proves the suite is green

Swap ``ScriptedModel`` for a real model to run it end to end::

    from smolagents import InferenceClientModel

    model = InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct")

Nothing else in the harness changes.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from smolagents.guard import Budget, GuardedHarness, TaskKind
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Model,
)


APP_SOURCE = '''"""Tiny app module."""


def add(a, b):
    return a - b
'''

TEST_SOURCE = """from app import add


def test_add():
    assert add(1, 2) == 3
"""

PATCH = {"path": "app.py", "old_text": "    return a - b", "new_text": "    return a + b"}

FIX_DELIVERABLE = {
    "summary": "Changed add() to return the sum, so the failing test now passes.",
    "changed_files": ["app.py"],
    "test_command": "pytest",
}


class ScriptedModel(Model):
    """Replays a fixed list of tool calls; records every prompt it receives."""

    def __init__(self, script: list[ChatMessage]):
        super().__init__(model_id="scripted-demo")
        self.script = list(script)
        self.calls: list[list[ChatMessage]] = []

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None, **kwargs):
        self.calls.append(list(messages))
        if not self.script:
            raise RuntimeError("the scripted model ran out of responses")
        return self.script.pop(0)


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


def make_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "app.py").write_text(APP_SOURCE, encoding="utf-8")
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_app.py").write_text(TEST_SOURCE, encoding="utf-8")
    return root


def demo_understand(repo: Path) -> None:
    deliverable = {
        "summary": "The add() helper returns the difference, not the sum of its two arguments.",
        "findings": [
            {
                "path": "app.py",
                "start_line": 4,
                "end_line": 5,
                "claim": "add returns a - b instead of a + b",
                "evidence_call_id": "call_read",
            }
        ],
        "unanswered": [],
    }
    model = ScriptedModel(
        [
            call("read_file", {"path": "app.py", "start_line": 1, "end_line": 5}, "call_read"),
            call("final_answer", {"deliverable": deliverable}, "call_final"),
        ]
    )
    harness = GuardedHarness.create(repo_root=repo, model=model, task_kind=TaskKind.UNDERSTAND)
    result = harness.run("What does add() do?")
    print("\n[understand] status:", result.status.value, "stop:", result.stop_reason.value)
    print("[understand] accepted deliverable:", json.dumps(result.deliverable["summary"]))
    _print_audit_tail(harness)


def demo_fix(repo: Path) -> None:
    model = ScriptedModel(
        [
            call("apply_patch", PATCH, "call_write"),
            call("run_tests", {"target": "all"}, "call_tests"),
            call("final_answer", {"deliverable": FIX_DELIVERABLE}, "call_final"),
        ]
    )
    harness = GuardedHarness.create(
        repo_root=repo,
        model=model,
        task_kind=TaskKind.FIX,
        budget=Budget(max_steps=8, max_tool_calls=40, max_tokens=200_000, max_wall_seconds=600),
    )

    paused = harness.run("Make the test suite pass.")
    print("\n[fix] first pass:", paused.status.value, "stop:", paused.stop_reason.value)
    print("[fix] file untouched:", "return a - b" in (repo / "app.py").read_text(encoding="utf-8"))

    approval_id = paused.pending_approvals[0]["approval_id"]
    harness.approve(approval_id, actor="demo-reviewer")
    print("[fix] approved:", approval_id)

    finished = harness.resume()
    print("[fix] resumed:", finished.status.value, "success:", finished.success)
    print("[fix] file now:", json.dumps((repo / "app.py").read_text(encoding="utf-8").splitlines()[-1]))
    print("[fix] committed ops:", [op.path for op in harness.runtime.state.ops if op.state.value == "COMMITTED"])

    checkpoints = sorted(harness.runtime.checkpoints.dir.glob("ckpt-*.json"))
    print("[fix] checkpoints written:", len(checkpoints))
    print("[fix] resume brief contains rollback marker:", "did NOT take effect" not in harness._resume_brief())
    _print_audit_tail(harness)


def _print_audit_tail(harness: GuardedHarness, limit: int = 8) -> None:
    timeline = harness.runtime.audit.timeline(harness.runtime.run_id)
    print(f"  audit events: {len(timeline)} (showing last {limit})")
    for event in timeline[-limit:]:
        detail = event.get("rule") or event.get("decision") or event.get("status") or ""
        print(f"  - {event['seq']:>3} {event['type']:<24} {detail}")
    print("  run dir:", harness.run_dir)


def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="guard-demo-"))
    repo = make_repo(workdir / "repo")
    try:
        demo_understand(repo)
        demo_fix(repo)
    finally:
        print("\nartifacts kept under:", workdir)


if __name__ == "__main__":
    main()
