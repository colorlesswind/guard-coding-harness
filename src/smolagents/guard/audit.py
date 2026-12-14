"""Append-only audit log.

Every decision, approval, execution and result is written as one JSON line and
flushed to disk immediately, so that the log can be replayed after a crash.
Records are never modified or deleted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .common import json_safe, now


class AuditLog:
    """One append-only JSONL file per run directory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq_by_run: dict[str, int] = {}
        self._load_sequence()

    def _load_sequence(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                run_id = record.get("run_id")
                seq = record.get("seq")
                if isinstance(run_id, str) and isinstance(seq, int):
                    self._seq_by_run[run_id] = max(self._seq_by_run.get(run_id, 0), seq)

    def append(self, run_id: str, event_type: str, tool_call_id: str | None = None, **fields: Any) -> dict:
        seq = self._seq_by_run.get(run_id, 0) + 1
        self._seq_by_run[run_id] = seq
        record: dict[str, Any] = {"seq": seq, "ts": now(), "run_id": run_id, "type": event_type}
        if tool_call_id is not None:
            record["tool_call_id"] = tool_call_id
        for key, value in fields.items():
            record[key] = json_safe(value)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return record

    def read(self, run_id: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        records: list[dict] = []
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if run_id is None or record.get("run_id") == run_id:
                    records.append(record)
        return records

    def timeline(self, run_id: str) -> list[dict]:
        return sorted(self.read(run_id), key=lambda item: item.get("seq", 0))

    def by_tool_call(self, run_id: str, tool_call_id: str) -> list[dict]:
        return [record for record in self.timeline(run_id) if record.get("tool_call_id") == tool_call_id]

    def explain(self, run_id: str, tool_call_id: str) -> dict:
        """Reconstruct the full decision chain for one tool call."""
        events = self.by_tool_call(run_id, tool_call_id)
        decision = next((event for event in events if event["type"] == "policy_decision"), None)
        approval = next((event for event in events if event["type"].startswith("approval_")), None)
        execution = next(
            (event for event in events if event["type"] in {"tool_finished", "tool_failed", "write_committed"}),
            None,
        )
        return {
            "run_id": run_id,
            "tool_call_id": tool_call_id,
            "decision": decision.get("decision") if decision else None,
            "rule": decision.get("rule") if decision else None,
            "actor": decision.get("actor") if decision else None,
            "reason": decision.get("reason") if decision else None,
            "approval": approval,
            "execution": execution,
            "events": events,
        }
