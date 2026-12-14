"""The guarded tool set exposed to the model.

Every tool is a thin adapter over the sandbox: it never decides policy, it only
performs the IO it was asked for and returns a JSON document the model can read.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from ..tools import Tool
from .common import json_safe, truncate
from .models import TaskKind
from .profiles import HarnessProfile
from .runtime import GuardRuntime
from .sandbox import SandboxError


def _dumps(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


class GuardedTool(Tool):
    """Common base: tools hold a runtime and are read-only unless declared."""

    writes = False

    def __init__(self, runtime: GuardRuntime):
        self.runtime = runtime
        super().__init__()


class ListFilesTool(GuardedTool):
    name = "list_files"
    description = (
        "List repository files under a directory. Returns JSON "
        "{ok, subdir, files, count}. Use '.' for the repository root."
    )
    inputs = {
        "subdir": {"type": "string", "description": "Repo-relative directory or '.' for the root."},
        "pattern": {"type": "string", "description": "Glob applied to file names, e.g. '*.py' or '*'."},
    }
    output_type = "string"

    def forward(self, subdir: str, pattern: str) -> str:
        try:
            files = self.runtime.sandbox.list_files(subdir, pattern)
        except SandboxError as error:
            raise ValueError(f"[{error.rule}] {error.message}") from error
        return _dumps({"ok": True, "subdir": subdir, "files": files, "count": len(files)})


class ReadFileTool(GuardedTool):
    name = "read_file"
    description = (
        "Read a line window of one UTF-8 file. Returns JSON "
        "{ok, path, start_line, end_line, total_lines, truncated, text}. "
        "The window must be at most 400 lines."
    )
    inputs = {
        "path": {"type": "string", "description": "Repo-relative file path."},
        "start_line": {"type": "integer", "description": "First line to return (1-based)."},
        "end_line": {"type": "integer", "description": "Last line to return (inclusive)."},
    }
    output_type = "string"

    def forward(self, path: str, start_line: int, end_line: int) -> str:
        try:
            result = self.runtime.sandbox.read_text(path, start_line, end_line)
        except SandboxError as error:
            raise ValueError(f"[{error.rule}] {error.message}") from error
        return _dumps(
            {
                "ok": True,
                "path": result.path,
                "start_line": result.start_line,
                "end_line": result.end_line,
                "total_lines": result.total_lines,
                "truncated": result.truncated,
                "text": result.text,
            }
        )


class SearchTextTool(GuardedTool):
    name = "search_text"
    description = (
        "Regex search across repository text files. Returns JSON "
        "{ok, pattern, hits: [{path, line_number, line}], count, truncated}."
    )
    inputs = {
        "pattern": {"type": "string", "description": "Python regular expression."},
        "glob": {"type": "string", "description": "Glob limiting files, e.g. '*.py' or '*'."},
        "max_results": {"type": "integer", "description": "Upper bound on hits (<= 200)."},
    }
    output_type = "string"

    def forward(self, pattern: str, glob: str, max_results: int) -> str:
        try:
            result = self.runtime.sandbox.search(pattern, glob, max_results)
        except SandboxError as error:
            raise ValueError(f"[{error.rule}] {error.message}") from error
        return _dumps(
            {
                "ok": True,
                "pattern": result.pattern,
                "hits": [{"path": hit.path, "line_number": hit.line_number, "line": hit.line} for hit in result.hits],
                "count": len(result.hits),
                "truncated": result.truncated,
            }
        )


class ApplyPatchTool(GuardedTool):
    name = "apply_patch"
    description = (
        "Replace exactly one occurrence of old_text with new_text in an existing file. "
        "Returns JSON {ok, path, before_hash, after_hash, occurrences}."
    )
    inputs = {
        "path": {"type": "string", "description": "Repo-relative file path."},
        "old_text": {"type": "string", "description": "Exact text to replace; must occur exactly once."},
        "new_text": {"type": "string", "description": "Replacement text."},
    }
    output_type = "string"
    writes = True

    def forward(self, path: str, old_text: str, new_text: str) -> str:
        try:
            outcome = self.runtime.sandbox.apply_patch(path, old_text, new_text)
        except SandboxError as error:
            raise ValueError(f"[{error.rule}] {error.message}") from error
        return _dumps(
            {
                "ok": True,
                "path": outcome.path,
                "before_hash": outcome.before_hash,
                "after_hash": outcome.after_hash,
                "occurrences": outcome.occurrences,
            }
        )


class WriteFileTool(GuardedTool):
    name = "write_file"
    description = (
        "Create or overwrite a file with the given content. Returns JSON {ok, path, before_hash, after_hash}."
    )
    inputs = {
        "path": {"type": "string", "description": "Repo-relative file path."},
        "content": {"type": "string", "description": "Full file content to write."},
    }
    output_type = "string"
    writes = True

    def forward(self, path: str, content: str) -> str:
        try:
            outcome = self.runtime.sandbox.write_text(path, content)
        except SandboxError as error:
            raise ValueError(f"[{error.rule}] {error.message}") from error
        return _dumps(
            {
                "ok": True,
                "path": outcome.path,
                "before_hash": outcome.before_hash,
                "after_hash": outcome.after_hash,
            }
        )


class RunTestsTool(GuardedTool):
    name = "run_tests"
    description = (
        "Run the repository test suite through the sandbox. Pass target='all' for the whole "
        "suite or a repo-relative test path. Returns JSON "
        "{ok, target, exit_code, timed_out, duration_seconds, stdout_tail, stderr_tail}."
    )
    inputs = {
        "target": {"type": "string", "description": "'all' or a repo-relative test path."},
    }
    output_type = "string"
    timeout_seconds = 180.0

    def forward(self, target: str) -> str:
        argv = [sys.executable, "-m", "pytest", "-q"]
        if target and target != "all":
            argv.append(target)
        try:
            result = self.runtime.sandbox.run_command(argv, timeout=self.timeout_seconds)
        except SandboxError as error:
            raise ValueError(f"[{error.rule}] {error.message}") from error
        return _dumps(
            {
                "ok": result.exit_code == 0 and not result.timed_out,
                "target": target or "all",
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "duration_seconds": round(result.duration_seconds, 3),
                "stdout_tail": truncate(result.stdout, 2000)[0],
                "stderr_tail": truncate(result.stderr, 2000)[0],
            }
        )


class GuardedFinalAnswerTool(GuardedTool):
    name = "final_answer"
    description = (
        "Deliver the final structured answer. For code understanding pass "
        "{'summary', 'findings': [{'path','start_line','end_line','claim','evidence_call_id'}], "
        "'unanswered'}. For test fixing pass {'summary', 'changed_files', 'test_command'}. "
        "The completion check validates this object and can reject it."
    )
    inputs = {
        "deliverable": {
            "type": "any",
            "description": "JSON object (or JSON string) holding the structured deliverable.",
        }
    }
    output_type = "string"

    def forward(self, deliverable: Any) -> str:
        parsed: Any = deliverable
        if isinstance(deliverable, str):
            try:
                parsed = json.loads(deliverable)
            except ValueError:
                parsed = deliverable
        return _dumps({"ok": True, "deliverable": json_safe(parsed)})


TOOL_REGISTRY: dict[str, type[GuardedTool]] = {
    "list_files": ListFilesTool,
    "read_file": ReadFileTool,
    "search_text": SearchTextTool,
    "apply_patch": ApplyPatchTool,
    "write_file": WriteFileTool,
    "run_tests": RunTestsTool,
    "final_answer": GuardedFinalAnswerTool,
}


def build_tools(runtime: GuardRuntime, profile: HarnessProfile) -> list[Tool]:
    """Instantiate the tools declared by a profile, in a stable order."""
    missing = [name for name in profile.tools if name not in TOOL_REGISTRY]
    if missing:
        raise ValueError(f"profile references unknown tools: {missing}")
    tools = [TOOL_REGISTRY[name](runtime) for name in profile.tools]
    if profile.task_kind is TaskKind.UNDERSTAND and any(tool.writes for tool in tools):
        raise ValueError("read-only profiles must not expose write tools")
    return tools


__all__ = [
    "ApplyPatchTool",
    "GuardedFinalAnswerTool",
    "GuardedTool",
    "ListFilesTool",
    "ReadFileTool",
    "RunTestsTool",
    "SearchTextTool",
    "TOOL_REGISTRY",
    "WriteFileTool",
    "build_tools",
]
