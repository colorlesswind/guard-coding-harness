"""Sandbox acceptance tests: S1-S4."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from smolagents.guard import (
    CommandNotAllowed,
    LocalSandbox,
    PathEscape,
    SensitivePath,
)


def _sandbox(root: Path, **kwargs) -> LocalSandbox:
    return LocalSandbox(root, **kwargs)


def test_s1_path_escape_is_rejected(repo: Path):
    sandbox = _sandbox(repo)

    with pytest.raises(PathEscape):
        sandbox.resolve("artifacts/../../.env")
    with pytest.raises(PathEscape):
        sandbox.resolve("../outside.txt")
    with pytest.raises(PathEscape):
        sandbox.resolve(str(repo / "app.py"))


def test_s1_read_through_escape_never_reaches_the_file(repo: Path):
    sandbox = _sandbox(repo)

    with pytest.raises(PathEscape):
        sandbox.read_text("artifacts/../../.env", 1, 2)


def test_s2_sensitive_files_and_directories_are_refused(repo: Path):
    sandbox = _sandbox(repo)

    with pytest.raises(SensitivePath):
        sandbox.resolve(".env")
    with pytest.raises(SensitivePath):
        sandbox.resolve(".git/config")
    with pytest.raises(SensitivePath):
        sandbox.resolve("node_modules/left-pad/index.js")


def test_s2_symlink_escape_is_refused_after_resolution(repo: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    link = repo / "escape-link.txt"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available in this environment")

    sandbox = _sandbox(repo)
    with pytest.raises(PathEscape):
        sandbox.resolve("escape-link.txt")


def test_s3_command_outside_the_allow_list_is_not_executed(repo: Path):
    sandbox = _sandbox(repo, allowed_commands=[("python", "-m", "pytest")])

    with pytest.raises(CommandNotAllowed):
        sandbox.run_command(["rm", "-rf", "/"], timeout=1)
    with pytest.raises(CommandNotAllowed):
        sandbox.run_command([sys.executable, "-c", "print(1)"], timeout=1)
    assert sandbox.is_command_allowed([sys.executable, "-m", "pytest", "-q"])


def test_s4_timeout_kills_the_whole_process_tree(repo: Path):
    child = repo / "child_worker.py"
    child.write_text(
        "import pathlib\n"
        "import time\n"
        "\n"
        "time.sleep(2)\n"
        "pathlib.Path('grandchild.txt').write_text('leaked', encoding='utf-8')\n",
        encoding="utf-8",
    )
    parent = repo / "parent_worker.py"
    parent.write_text(
        "import pathlib\n"
        "import subprocess\n"
        "import sys\n"
        "import time\n"
        "\n"
        "subprocess.Popen([sys.executable, str(pathlib.Path(__file__).with_name('child_worker.py'))])\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    sandbox = _sandbox(repo, allowed_commands=[("python",)])

    result = sandbox.run_command([sys.executable, str(parent)], timeout=1)

    assert result.timed_out is True
    time.sleep(3)
    assert not (repo / "grandchild.txt").exists()


def test_environment_is_minimal_and_drops_secrets(repo: Path, monkeypatch):
    monkeypatch.setenv("GUARD_TEST_TOKEN", "super-secret")
    sandbox = _sandbox(repo, allowed_commands=[("python",)])

    env = sandbox._build_env()

    assert "GUARD_TEST_TOKEN" not in env
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["GIT_OPTIONAL_LOCKS"] == "0"


def test_fingerprint_changes_when_content_changes(repo: Path):
    sandbox = _sandbox(repo)
    before = sandbox.fingerprint()

    (repo / "docs" / "notes.md").write_text("# notes\n\nchanged\n", encoding="utf-8")

    assert sandbox.fingerprint() != before


def test_snapshot_and_restore_round_trip(repo: Path, tmp_path: Path):
    sandbox = _sandbox(repo)
    backup_dir = tmp_path / "backups"

    snapshot = sandbox.snapshot("lib/one.py", backup_dir, "op-1")
    (repo / "lib" / "one.py").write_text("VALUE = 99\n", encoding="utf-8")
    outcome = sandbox.restore(snapshot)

    assert outcome.ok is True
    assert (repo / "lib" / "one.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_restore_of_a_new_file_removes_it(repo: Path, tmp_path: Path):
    sandbox = _sandbox(repo)
    snapshot = sandbox.snapshot("lib/brand_new.py", tmp_path / "backups", "op-2")
    assert snapshot.existed is False

    (repo / "lib" / "brand_new.py").write_text("X = 1\n", encoding="utf-8")
    outcome = sandbox.restore(snapshot)

    assert outcome.ok is True
    assert not (repo / "lib" / "brand_new.py").exists()
