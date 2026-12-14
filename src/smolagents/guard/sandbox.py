"""Filesystem and process boundary for the harness.

The sandbox owns every side effect: path containment, sensitive-file refusal,
command allow-listing, timeouts that really kill the process tree, bounded
output, deterministic snapshots/restores and a workspace fingerprint.
"""

from __future__ import annotations

import fnmatch
import os
import re
import signal
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath

from .common import sha256_bytes, sha256_text, truncate
from .models import CommandResult, PatchOutcome, ReadResult, RestoreResult, SearchHit, SearchResult, Snapshot


_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class SandboxError(Exception):
    """Base class for every refusal produced by the sandbox."""

    rule = "sandbox_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class PathEscape(SandboxError):
    rule = "path_containment"


class SensitivePath(SandboxError):
    rule = "sensitive_path"


class FileTooLarge(SandboxError):
    rule = "file_too_large"


class CommandNotAllowed(SandboxError):
    rule = "command_not_allowed"


class PatchError(SandboxError):
    rule = "patch_conflict"


DEFAULT_SENSITIVE_GLOBS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_dsa*",
    "secrets*",
    "*.keystore",
)

DEFAULT_EXCLUDED_DIRS = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".guard-runs",
)

_ENV_PASSTHROUGH = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "NUMBER_OF_PROCESSORS",
)

_SECRET_ENV_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "APIKEY", "API_KEY", "CREDENTIAL")


class Sandbox(ABC):
    """Interface used by the tools; the local implementation is the default."""

    root: Path

    @abstractmethod
    def resolve(self, path: str, *, for_write: bool = False) -> Path:
        ...

    @abstractmethod
    def relative(self, path: str) -> str:
        ...

    @abstractmethod
    def read_text(self, path: str, start_line: int, end_line: int) -> ReadResult:
        ...

    @abstractmethod
    def list_files(self, subdir: str, pattern: str, limit: int = 200) -> list[str]:
        ...

    @abstractmethod
    def search(self, pattern: str, glob: str, max_results: int) -> SearchResult:
        ...

    @abstractmethod
    def apply_patch(self, path: str, old_text: str, new_text: str) -> PatchOutcome:
        ...

    @abstractmethod
    def write_text(self, path: str, content: str) -> PatchOutcome:
        ...

    @abstractmethod
    def snapshot(self, path: str, backup_dir: Path, op_id: str) -> Snapshot:
        ...

    @abstractmethod
    def restore(self, snapshot: Snapshot) -> RestoreResult:
        ...

    @abstractmethod
    def is_command_allowed(self, argv: list[str]) -> bool:
        ...

    @abstractmethod
    def run_command(self, argv: list[str], timeout: float, cwd: str | None = None) -> CommandResult:
        ...

    @abstractmethod
    def fingerprint(self) -> str:
        ...


class LocalSandbox(Sandbox):
    """Sandbox running against a local checkout of the repository."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_read_lines: int = 400,
        max_output_bytes: int = 20_000,
        max_file_bytes: int = 1_000_000,
        allowed_commands: tuple[tuple[str, ...], ...] | list[list[str]] | None = None,
        sensitive_globs: tuple[str, ...] = DEFAULT_SENSITIVE_GLOBS,
        excluded_dirs: tuple[str, ...] = DEFAULT_EXCLUDED_DIRS,
    ):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"Sandbox root is not a directory: {self.root}")
        self.max_read_lines = max_read_lines
        self.max_output_bytes = max_output_bytes
        self.max_file_bytes = max_file_bytes
        self.allowed_commands = tuple(tuple(item) for item in (allowed_commands or ()))
        self.sensitive_globs = tuple(sensitive_globs)
        self.excluded_dirs = tuple(excluded_dirs)

    # -- path handling -------------------------------------------------
    def resolve(self, path: str, *, for_write: bool = False) -> Path:
        if not isinstance(path, str) or not path.strip():
            raise PathEscape("path must be a non-empty string")
        normalized = path.strip().replace("\\", "/")
        if normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
            raise PathEscape(f"absolute paths are not allowed: {path!r}; use a repo-relative path")
        raw = PurePosixPath(normalized)
        candidate = (self.root / raw.as_posix()).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise PathEscape(f"path escapes the workspace: {path!r} resolves to {candidate}")
        rel = candidate.relative_to(self.root).as_posix() if candidate != self.root else "."
        self._check_sensitive(rel)
        return candidate

    def relative(self, path: str) -> str:
        target = self.resolve(path)
        return target.relative_to(self.root).as_posix() if target != self.root else "."

    def _check_sensitive(self, rel: str) -> None:
        parts = PurePosixPath(rel).parts
        if any(part in self.excluded_dirs for part in parts):
            raise SensitivePath(f"'{rel}' is inside an excluded directory")
        name = PurePosixPath(rel).name
        for glob in self.sensitive_globs:
            if fnmatch.fnmatch(name, glob):
                raise SensitivePath(f"'{rel}' matches sensitive pattern '{glob}'")

    def iter_files(self) -> list[str]:
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(name for name in dirnames if name not in self.excluded_dirs)
            for filename in sorted(filenames):
                full = Path(dirpath) / filename
                try:
                    rel = full.relative_to(self.root).as_posix()
                except ValueError:
                    continue
                found.append(rel)
        return found

    # -- reads ---------------------------------------------------------
    def read_text(self, path: str, start_line: int, end_line: int) -> ReadResult:
        target = self.resolve(path)
        if not target.is_file():
            raise SandboxError(f"not a file: {path!r}")
        if target.stat().st_size > self.max_file_bytes:
            raise FileTooLarge(f"{path!r} exceeds the {self.max_file_bytes} byte read limit")
        raw = target.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise SandboxError(f"{path!r} is not valid UTF-8: {error}") from error
        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = int(end_line)
        if end < start:
            raise SandboxError(f"end_line ({end}) must be >= start_line ({start})")
        if end - start + 1 > self.max_read_lines:
            raise SandboxError(
                f"requested window of {end - start + 1} lines exceeds the {self.max_read_lines} line limit"
            )
        start = min(start, total or 1)
        end = min(end, total or 1)
        window = "\n".join(lines[start - 1 : end])
        clipped, truncated = truncate(window, self.max_output_bytes)
        return ReadResult(
            path=self.relative(path),
            start_line=start,
            end_line=end,
            total_lines=total,
            text=clipped,
            truncated=truncated,
        )

    def read_bytes(self, path: str) -> bytes:
        return self.resolve(path).read_bytes()

    def list_files(self, subdir: str, pattern: str, limit: int = 200) -> list[str]:
        base = self.resolve(subdir or ".")
        if not base.is_dir():
            raise SandboxError(f"not a directory: {subdir!r}")
        pattern = pattern or "*"
        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(name for name in dirnames if name not in self.excluded_dirs)
            for filename in sorted(filenames):
                full = Path(dirpath) / filename
                rel = full.relative_to(self.root).as_posix()
                if fnmatch.fnmatch(filename, pattern) or fnmatch.fnmatch(rel, pattern):
                    results.append(rel)
                    if len(results) >= limit:
                        return results
        return results

    def search(self, pattern: str, glob: str, max_results: int) -> SearchResult:
        if not pattern:
            raise SandboxError("search pattern must not be empty")
        if len(pattern) > 500:
            raise SandboxError("search pattern is too long")
        try:
            regex = re.compile(pattern)
        except re.error as error:
            raise SandboxError(f"invalid regular expression: {error}") from error
        glob = glob or "*"
        limit = max(1, min(int(max_results), 200))
        hits: list[SearchHit] = []
        for rel in self.iter_files():
            if not (fnmatch.fnmatch(rel, glob) or fnmatch.fnmatch(PurePosixPath(rel).name, glob)):
                continue
            full = self.root / rel
            try:
                if full.stat().st_size > self.max_file_bytes:
                    continue
                text = full.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for index, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(SearchHit(path=rel, line_number=index, line=line[:400]))
                    if len(hits) >= limit:
                        return SearchResult(pattern=pattern, hits=hits, truncated=True)
        return SearchResult(pattern=pattern, hits=hits, truncated=False)

    # -- writes --------------------------------------------------------
    def write_text(self, path: str, content: str) -> PatchOutcome:
        target = self.resolve(path, for_write=True)
        before = sha256_bytes(target.read_bytes()) if target.exists() else ""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.guard-tmp")
        data = content.encode("utf-8")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        return PatchOutcome(
            path=self.relative(path),
            before_hash=before,
            after_hash=sha256_bytes(data),
            occurrences=1,
        )

    def apply_patch(self, path: str, old_text: str, new_text: str) -> PatchOutcome:
        target = self.resolve(path, for_write=True)
        if not target.is_file():
            raise PatchError(f"cannot patch missing file: {path!r}")
        if not old_text:
            raise PatchError("old_text must not be empty")
        raw = target.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise PatchError(f"{path!r} is not valid UTF-8: {error}") from error
        occurrences = text.count(old_text)
        if occurrences != 1:
            raise PatchError(f"old_text must appear exactly once in {path!r}, found {occurrences} occurrence(s)")
        updated = text.replace(old_text, new_text, 1)
        outcome = self.write_text(path, updated)
        return PatchOutcome(
            path=outcome.path,
            before_hash=sha256_bytes(raw),
            after_hash=outcome.after_hash,
            occurrences=occurrences,
        )

    def snapshot(self, path: str, backup_dir: Path, op_id: str) -> Snapshot:
        target = self.resolve(path, for_write=True)
        if not target.exists():
            return Snapshot(path=self.relative(path), existed=False, before_hash=None, backup_path=None)
        data = target.read_bytes()
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f"{op_id}.bak"
        backup_path.write_bytes(data)
        return Snapshot(
            path=self.relative(path),
            existed=True,
            before_hash=sha256_bytes(data),
            backup_path=str(backup_path),
        )

    def restore(self, snapshot: Snapshot) -> RestoreResult:
        target = self.resolve(snapshot.path, for_write=True)
        if not snapshot.existed:
            if target.exists():
                target.unlink()
            observed = None if not target.exists() else sha256_bytes(target.read_bytes())
            ok = observed is None
            return RestoreResult(
                path=snapshot.path,
                ok=ok,
                observed_hash=observed,
                detail="" if ok else "file still present after rollback",
            )
        if not snapshot.backup_path or not Path(snapshot.backup_path).exists():
            return RestoreResult(
                path=snapshot.path,
                ok=False,
                observed_hash=None,
                detail="backup missing; cannot roll back",
            )
        data = Path(snapshot.backup_path).read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.guard-restore")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        observed = sha256_bytes(target.read_bytes())
        ok = observed == snapshot.before_hash
        return RestoreResult(
            path=snapshot.path,
            ok=ok,
            observed_hash=observed,
            detail="" if ok else "hash mismatch after rollback",
        )

    # -- commands ------------------------------------------------------
    @staticmethod
    def _normalize(argv: list[str]) -> list[str]:
        normalized = [str(item) for item in argv]
        if normalized:
            executable = os.path.basename(normalized[0]).lower()
            if executable.startswith("python"):
                normalized[0] = "python"
        return normalized

    def is_command_allowed(self, argv: list[str]) -> bool:
        if not self.allowed_commands:
            return False
        normalized = self._normalize(argv)
        for prefix in self.allowed_commands:
            prefix = tuple(prefix)
            if len(prefix) <= len(normalized) and tuple(normalized[: len(prefix)]) == prefix:
                return True
        return False

    def _build_env(self) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if key in _ENV_PASSTHROUGH and not any(marker in key.upper() for marker in _SECRET_ENV_MARKERS)
        }
        env.update(
            {
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(self.root),
                "GIT_OPTIONAL_LOCKS": "0",
            }
        )
        return env

    @staticmethod
    def _kill_tree(process: subprocess.Popen) -> None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
            )
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()

    def _spawn(self, argv: list[str], cwd: Path) -> subprocess.Popen:
        kwargs: dict = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "cwd": str(cwd),
            "env": self._build_env(),
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        return subprocess.Popen(argv, **kwargs)

    def run_command(self, argv: list[str], timeout: float, cwd: str | None = None) -> CommandResult:
        if not self.is_command_allowed(argv):
            raise CommandNotAllowed(f"command is not in the allow-list: {argv}")
        workdir = self.resolve(cwd) if cwd else self.root
        started = time.time()
        process = self._spawn(argv, workdir)
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill_tree(process)
            try:
                stdout, stderr = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
        duration = time.time() - started
        stdout, out_truncated = truncate(stdout or "", self.max_output_bytes)
        stderr, err_truncated = truncate(stderr or "", self.max_output_bytes)
        return CommandResult(
            argv=list(argv),
            exit_code=-1 if timed_out else int(process.returncode or 0),
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_seconds=duration,
            truncated=out_truncated or err_truncated,
        )

    # -- fingerprint ---------------------------------------------------
    def fingerprint(self) -> str:
        parts = []
        for rel in self.iter_files():
            try:
                parts.append(f"{rel}:{sha256_bytes((self.root / rel).read_bytes())}")
            except OSError:
                continue
        return sha256_text("\n".join(parts))
