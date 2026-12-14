"""Task profiles: the declarative part of the harness policy."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import Budget, TaskKind


@dataclass(frozen=True)
class HarnessProfile:
    """Everything that distinguishes one task kind from another."""

    task_kind: TaskKind
    tools: tuple[str, ...]
    allows_writes: bool
    requires_approval_for_writes: bool
    allowed_write_globs: tuple[str, ...]
    allowed_commands: tuple[tuple[str, ...], ...]
    max_identical_calls: int
    instructions: str
    budget: Budget = field(default_factory=Budget)
    acceptance_max_failures: int = 3


UNDERSTAND_INSTRUCTIONS = """\
You are a guarded repository analyst. You may only read the workspace: listing
files, reading line windows and searching text. You must never claim to have
changed anything.

Deliver your answer with the `final_answer` tool and a JSON object of the form:
{
  "summary": "one paragraph answering the question",
  "findings": [
    {"path": "src/app.py", "start_line": 10, "end_line": 24,
     "claim": "what this code does", "evidence_call_id": "call_2"}
  ],
  "unanswered": ["open questions, if any"]
}

Every finding must cite an `evidence_call_id` from a `read_file` call you
actually made, and its line window must overlap that call's window.
"""

FIX_INSTRUCTIONS = """\
You are a guarded repository fixer. Read before you write, keep edits minimal,
and make the failing tests pass without weakening them.

Write access requires human approval: a write call will pause the run and come
back with an approval ticket. After approval the same call is executed once;
repeating it afterwards is rejected.

When the suite is green, deliver your answer with the `final_answer` tool and a
JSON object of the form:
{
  "summary": "what was wrong and what you changed",
  "changed_files": ["src/app.py"],
  "test_command": "pytest"
}

The completion check re-reads the recorded test evidence, so run the tests
after your last edit.
"""


CODE_UNDERSTANDING = HarnessProfile(
    task_kind=TaskKind.UNDERSTAND,
    tools=("list_files", "read_file", "search_text", "final_answer"),
    allows_writes=False,
    requires_approval_for_writes=True,
    allowed_write_globs=(),
    allowed_commands=(),
    max_identical_calls=2,
    instructions=UNDERSTAND_INSTRUCTIONS,
    budget=Budget(max_steps=16, max_tool_calls=48, max_tokens=200_000, max_wall_seconds=900.0),
)

TEST_FIX = HarnessProfile(
    task_kind=TaskKind.FIX,
    tools=("list_files", "read_file", "search_text", "apply_patch", "write_file", "run_tests", "final_answer"),
    allows_writes=True,
    requires_approval_for_writes=True,
    allowed_write_globs=("src/*", "src/**", "app.py"),
    allowed_commands=(("python", "-m", "pytest"), ("pytest",)),
    max_identical_calls=2,
    instructions=FIX_INSTRUCTIONS,
    budget=Budget(max_steps=24, max_tool_calls=80, max_tokens=300_000, max_wall_seconds=1800.0),
)


def profile_for(task_kind: TaskKind) -> HarnessProfile:
    if task_kind is TaskKind.UNDERSTAND:
        return CODE_UNDERSTANDING
    if task_kind is TaskKind.FIX:
        return TEST_FIX
    raise ValueError(f"Unsupported task kind: {task_kind!r}")
