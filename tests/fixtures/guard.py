"""Fixtures shared by the guarded harness tests."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from smolagents.guard import GuardedHarness, TaskKind
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Model,
)


APP_SOURCE = '''"""Tiny app module used by the guarded harness tests."""


def add(a, b):
    return a - b
'''

TEST_SOURCE = """from app import add


def test_add():
    assert add(1, 2) == 3
"""

PKG_SOURCE = '''"""Helper module."""


def double(value):
    return value * 2
'''

NOTES_SOURCE = "# notes\n\nhello world\n"


class ScriptedModel(Model):
    """Deterministic model that replays a script and records every prompt."""

    def __init__(self, script: list[ChatMessage]):
        super().__init__(model_id="scripted-guard")
        self.script = list(script)
        self.calls: list[list[ChatMessage]] = []

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None, **kwargs):
        self.calls.append(list(messages))
        if not self.script:
            raise RuntimeError("scripted model ran out of scripted responses")
        return self.script.pop(0)


def tool_call(name: str, arguments, call_id: str | None = None) -> ChatMessage:
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=f"calling {name}",
        tool_calls=[
            ChatMessageToolCall(
                id=call_id or f"call_{uuid.uuid4().hex[:8]}",
                type="function",
                function=ChatMessageToolCallFunction(name=name, arguments=arguments),
            )
        ],
    )


def multi_tool_call(specs: list[tuple[str, object]]) -> ChatMessage:
    calls = [
        ChatMessageToolCall(
            id=f"call_{uuid.uuid4().hex[:8]}",
            type="function",
            function=ChatMessageToolCallFunction(name=name, arguments=arguments),
        )
        for name, arguments in specs
    ]
    return ChatMessage(role=MessageRole.ASSISTANT, content="calling tools", tool_calls=calls)


def make_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "app.py").write_text(APP_SOURCE, encoding="utf-8")
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_app.py").write_text(TEST_SOURCE, encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "pkg.py").write_text(PKG_SOURCE, encoding="utf-8")
    (root / "lib").mkdir(exist_ok=True)
    (root / "lib" / "one.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "lib" / "two.py").write_text("OTHER = 2\n", encoding="utf-8")
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "notes.md").write_text(NOTES_SOURCE, encoding="utf-8")
    (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (root / "artifacts").mkdir(exist_ok=True)
    (root / "artifacts" / "keep.txt").write_text("keep\n", encoding="utf-8")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path / "repo")


@pytest.fixture
def guard_factory(repo: Path):
    def _make(script, task_kind: TaskKind = TaskKind.UNDERSTAND, **kwargs):
        model = ScriptedModel(script)
        harness = GuardedHarness.create(
            repo_root=repo,
            model=model,
            task_kind=task_kind,
            runs_root=repo / ".guard-runs",
            **kwargs,
        )
        return harness, model

    return _make
