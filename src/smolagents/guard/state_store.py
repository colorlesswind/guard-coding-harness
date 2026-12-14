"""Atomic persistence of :class:`RunState`.

The state file is replaced atomically so that a crash never leaves a
half-written document behind; checkpoints and backups live next to it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .models import Budget, RunState, TaskKind


class StateStore:
    """Owns the on-disk layout of a single run directory."""

    def __init__(self, root: str | Path, run_id: str):
        self.root = Path(root).resolve()
        self.run_id = run_id
        self.run_dir = self.root / run_id
        self.state_path = self.run_dir / "state.json"
        self.audit_path = self.run_dir / "audit.jsonl"
        self.backup_dir = self.run_dir / "backups"
        self.checkpoint_dir = self.run_dir / "checkpoints"
        for directory in (self.run_dir, self.backup_dir, self.checkpoint_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def exists(self) -> bool:
        return self.state_path.exists()

    def create(
        self,
        task: str,
        task_kind: TaskKind,
        budget: Budget | None = None,
        workspace_fingerprint: str | None = None,
    ) -> RunState:
        state = RunState(
            run_id=self.run_id,
            task=task,
            task_kind=task_kind,
            budget=Budget.from_dict((budget or Budget()).to_dict()),
            workspace_fingerprint=workspace_fingerprint,
        )
        self.save(state)
        return state

    def load(self) -> RunState:
        if not self.exists:
            raise FileNotFoundError(f"No run state at {self.state_path}")
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        return RunState.from_dict(payload)

    def save(self, state: RunState) -> None:
        payload: dict[str, Any] = state.to_dict()
        tmp_path = self.state_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self.state_path)
        self._fsync_directory(self.run_dir)

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        """Durably persist the rename on POSIX; a no-op where unsupported."""
        if os.name != "posix":
            return
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @classmethod
    def discover_runs(cls, root: str | Path) -> list[str]:
        root_path = Path(root).resolve()
        if not root_path.exists():
            return []
        return sorted(
            child.name for child in root_path.iterdir() if child.is_dir() and (child / "state.json").exists()
        )
