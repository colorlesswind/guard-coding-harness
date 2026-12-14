"""Small helpers shared by the guarded harness modules."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any


def now() -> float:
    """Current wall-clock timestamp."""
    return time.time()


def new_id(prefix: str) -> str:
    """Short, collision-resistant identifier with a readable prefix."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def json_safe(value: Any) -> Any:
    """Best-effort conversion to a JSON serialisable structure."""
    try:
        return json.loads(json.dumps(value, default=str, ensure_ascii=False))
    except (TypeError, ValueError):
        return str(value)


def digest_obj(value: Any) -> str:
    """Stable digest of a JSON-serialisable object (key order independent)."""
    payload = json.dumps(json_safe(value), sort_keys=True, ensure_ascii=False)
    return sha256_text(payload)


def truncate(text: str, limit: int) -> tuple[str, bool]:
    """Keep head and tail of ``text`` so that failures stay diagnosable."""
    if limit <= 0 or len(text) <= limit:
        return text, False
    head_len = limit // 2
    head = text[:head_len]
    tail = text[len(text) - (limit - head_len) :]
    dropped = len(text) - limit
    return f"{head}\n... [{dropped} chars truncated] ...\n{tail}", True
