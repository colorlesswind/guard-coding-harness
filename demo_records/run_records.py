"""Generate the guarded-harness submission records under ``demo_records/``.

Subcommands
-----------
without-llm        deterministic understand + fix scenarios (scripted model)
audit              a run containing a denial, an approval and a full audit trail
checkpoint-start   first process: stop when a write needs human approval
checkpoint-resume  second process: reload the checkpoint, approve and finish

The scenarios mirror ``examples/guard_harness_demo.py`` but write their run
directories to tracked ``runs/`` folders instead of a throwaway temp tree.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from smolagents.guard import Budget, GuardedHarness, TaskKind


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DEMO_PATH = ROOT / "examples" / "guard_harness_demo.py"

UNDERSTAND_DELIVERABLE = {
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


def load_demo():
    spec = importlib.util.spec_from_file_location("guard_harness_demo", DEMO_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def print_result(label: str, harness: GuardedHarness, result) -> None:
    print(f"[{label}] status={result.status.value} stop={result.stop_reason.value} success={result.success}")
    print(f"[{label}] run_dir={harness.run_dir}")


def write_timeline(harness: GuardedHarness, path: Path) -> None:
    events = harness.runtime.audit.timeline(harness.runtime.run_id)
    lines = [f"run_id: {harness.runtime.run_id}", f"events: {len(events)}", ""]
    for event in events:
        bits = [f"{event['seq']:>3}", str(event.get("ts", "")), event["type"]]
        for key in ("tool_call_id", "rule", "decision", "actor", "approval_id", "path", "status", "reason"):
            value = event.get(key)
            if value not in (None, ""):
                bits.append(f"{key}={value}")
        lines.append(" | ".join(bits))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_decision_chains(harness: GuardedHarness, path: Path, tool_call_ids: list[str]) -> None:
    audit = harness.runtime.audit
    chains = {call_id: audit.explain(harness.runtime.run_id, call_id) for call_id in tool_call_ids}
    path.write_text(json.dumps(chains, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cmd_without_llm(args: argparse.Namespace) -> int:
    demo = load_demo()
    out = BASE / "complete_run_without_llm"
    repo = fresh(out / "repo")
    runs = fresh(out / "runs")
    demo.make_repo(repo)

    print("== scenario 1: understand (read-only) ==")
    model = demo.ScriptedModel(
        [
            demo.call("read_file", {"path": "app.py", "start_line": 1, "end_line": 5}, "call_read"),
            demo.call("final_answer", {"deliverable": UNDERSTAND_DELIVERABLE}, "call_final"),
        ]
    )
    harness = GuardedHarness.create(
        repo_root=repo,
        model=model,
        task_kind=TaskKind.UNDERSTAND,
        runs_root=runs,
        run_id="run-understand",
    )
    result = harness.run("What does add() do?")
    print_result("understand", harness, result)
    print("[understand] deliverable:", json.dumps(result.deliverable["summary"]))
    write_timeline(harness, out / "audit_timeline_understand.txt")

    print("\n== scenario 2: fix (approval + resume) ==")
    model = demo.ScriptedModel(
        [
            demo.call("apply_patch", demo.PATCH, "call_write"),
            demo.call("run_tests", {"target": "all"}, "call_tests"),
            demo.call("final_answer", {"deliverable": demo.FIX_DELIVERABLE}, "call_final"),
        ]
    )
    harness = GuardedHarness.create(
        repo_root=repo,
        model=model,
        task_kind=TaskKind.FIX,
        runs_root=runs,
        run_id="run-fix",
        budget=Budget(max_steps=8, max_tool_calls=40, max_tokens=200_000, max_wall_seconds=600),
    )
    paused = harness.run("Make the test suite pass.")
    print_result("fix/first-pass", harness, paused)
    print("[fix] file untouched:", "return a - b" in (repo / "app.py").read_text(encoding="utf-8"))

    approval_id = paused.pending_approvals[0]["approval_id"]
    harness.approve(approval_id, actor="demo-reviewer")
    print("[fix] approved:", approval_id)

    finished = harness.resume()
    print_result("fix/resume", harness, finished)
    print("[fix] file now:", json.dumps((repo / "app.py").read_text(encoding="utf-8").splitlines()[-1]))
    print(
        "[fix] committed ops:",
        [op.path for op in harness.runtime.state.ops if op.state.value == "COMMITTED"],
    )
    print("[fix] checkpoints:", len(sorted(harness.runtime.checkpoints.dir.glob("ckpt-*.json"))))
    write_timeline(harness, out / "audit_timeline_fix.txt")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    demo = load_demo()
    out = BASE / "audit"
    repo = fresh(out / "repo")
    runs = fresh(out / "runs")
    demo.make_repo(repo)

    model = demo.ScriptedModel(
        [
            demo.call(
                "read_file",
                {"path": "artifacts/../../.env", "start_line": 1, "end_line": 1},
                "call_escape",
            ),
            demo.call("read_file", {"path": "app.py", "start_line": 1, "end_line": 5}, "call_read"),
            demo.call("apply_patch", demo.PATCH, "call_write"),
            demo.call("run_tests", {"target": "all"}, "call_tests"),
            demo.call("final_answer", {"deliverable": demo.FIX_DELIVERABLE}, "call_final"),
        ]
    )
    harness = GuardedHarness.create(
        repo_root=repo,
        model=model,
        task_kind=TaskKind.FIX,
        runs_root=runs,
        run_id="run-audit-demo",
    )

    paused = harness.run("Fix add() after checking a suspicious path.")
    print_result("audit/first-pass", harness, paused)
    print(
        "[audit] denied escape recorded:",
        any(
            event["type"] == "policy_decision"
            and event.get("tool_call_id") == "call_escape"
            and event.get("rule") == "path_containment"
            for event in harness.runtime.audit.timeline(harness.runtime.run_id)
        ),
    )

    approval_id = paused.pending_approvals[0]["approval_id"]
    harness.approve(approval_id, actor="audit-reviewer")
    print("[audit] approved:", approval_id)

    finished = harness.resume()
    print_result("audit/resume", harness, finished)
    print("[audit] deliverable:", json.dumps(finished.deliverable["summary"]))

    write_timeline(harness, out / "audit_timeline.txt")
    write_decision_chains(
        harness,
        out / "decision_chains.json",
        ["call_escape", "call_read", "call_write", "call_tests", "call_final"],
    )
    print("[audit] audit log:", harness.run_dir / "audit.jsonl")
    return 0


def cmd_checkpoint_start(args: argparse.Namespace) -> int:
    demo = load_demo()
    out = BASE / "checkpoint_resume"
    repo = fresh(out / "repo")
    runs = fresh(out / "runs")
    demo.make_repo(repo)

    model = demo.ScriptedModel([demo.call("apply_patch", demo.PATCH, "call_write")])
    harness = GuardedHarness.create(
        repo_root=repo,
        model=model,
        task_kind=TaskKind.FIX,
        runs_root=runs,
        run_id="run-resume-demo",
    )
    result = harness.run("Make the test suite pass.")
    checkpoints = sorted(harness.runtime.checkpoints.dir.glob("ckpt-*.json"))
    payload = {
        "process": "phase-1 (start)",
        "pid": os.getpid(),
        "run_id": harness.runtime.run_id,
        "run_dir": str(harness.run_dir),
        "status": result.status.value,
        "stop_reason": result.stop_reason.value,
        "pending_approvals": [item["approval_id"] for item in result.pending_approvals],
        "file_sha256": sha256(repo / "app.py"),
        "file_last_line": (repo / "app.py").read_text(encoding="utf-8").splitlines()[-1],
        "checkpoints": [path.name for path in checkpoints],
        "steps_used": harness.runtime.state.budget.steps_used,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    (out / "phase1_start.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_checkpoint_resume(args: argparse.Namespace) -> int:
    demo = load_demo()
    out = BASE / "checkpoint_resume"
    repo = out / "repo"
    run_dir = out / "runs" / "run-resume-demo"
    if not (run_dir / "state.json").exists():
        raise SystemExit(f"no checkpoint to resume at {run_dir}; run checkpoint-start first")

    before_hash = sha256(repo / "app.py")
    model = demo.ScriptedModel(
        [
            demo.call("run_tests", {"target": "all"}, "call_tests"),
            demo.call("final_answer", {"deliverable": demo.FIX_DELIVERABLE}, "call_final"),
        ]
    )
    harness = GuardedHarness.load(repo_root=repo, model=model, run_dir=run_dir)
    approval_id = next(item.approval_id for item in harness.runtime.state.approvals if not item.granted)
    harness.approve(approval_id, actor="second-process-reviewer")
    steps_before = harness.runtime.state.budget.steps_used

    result = harness.resume()
    after = (repo / "app.py").read_text(encoding="utf-8")
    checkpoints = sorted(harness.runtime.checkpoints.dir.glob("ckpt-*.json"))
    payload = {
        "process": "phase-2 (resume)",
        "pid": os.getpid(),
        "run_id": harness.runtime.run_id,
        "run_dir": str(harness.run_dir),
        "resumed_in_new_process": True,
        "approval_id": approval_id,
        "status": result.status.value,
        "stop_reason": result.stop_reason.value,
        "success": result.success,
        "steps_used_before_resume": steps_before,
        "steps_used_after_resume": harness.runtime.state.budget.steps_used,
        "committed_paths": sorted({op.path for op in harness.runtime.state.ops if op.state.value == "COMMITTED"}),
        "file_sha256_before_resume": before_hash,
        "file_sha256_after_resume": sha256(repo / "app.py"),
        "patched_occurrences": after.count("return a + b"),
        "file_last_line": after.splitlines()[-1],
        "checkpoints": [path.name for path in checkpoints],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    (out / "phase2_resume.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_with_llm(args: argparse.Namespace) -> int:
    from smolagents import OpenAIModel

    key = os.environ.get(args.api_key_env)
    if not key:
        raise SystemExit(f"set {args.api_key_env} in the environment before running with-llm")

    demo = load_demo()
    out = BASE / "complete_run_with_llm"
    repo = fresh(out / "repo")
    runs = fresh(out / "runs")
    demo.make_repo(repo)

    model = OpenAIModel(model_id=args.model, api_base=args.base_url, api_key=key)
    harness = GuardedHarness.create(
        repo_root=repo,
        model=model,
        task_kind=TaskKind.FIX,
        runs_root=runs,
        run_id="run-fix-llm",
    )

    result = harness.run("The test suite fails. Read the code, fix the bug, and make the tests pass.")
    print_result("llm/first-pass", harness, result)
    print("[llm] pending approvals:", [item["approval_id"] for item in result.pending_approvals])

    if result.pending_approvals:
        approval_id = result.pending_approvals[0]["approval_id"]
        harness.approve(approval_id, actor="llm-demo-reviewer")
        print("[llm] approved:", approval_id)
        result = harness.resume()
        print_result("llm/resume", harness, result)
    else:
        print("[llm] the model finished without requesting a write; nothing to approve")

    before_lines = demo.APP_SOURCE.splitlines(keepends=True)
    after_lines = (repo / "app.py").read_text(encoding="utf-8").splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(before_lines, after_lines, fromfile="a/app.py", tofile="b/app.py"))
    (out / "diff.txt").write_text(diff, encoding="utf-8")

    evidence = [
        {"kind": item.kind, "path": item.path, "passed": item.passed, "valid": item.valid}
        for item in harness.runtime.state.evidence
    ]
    summary = {
        "model": args.model,
        "api_base": args.base_url,
        "run_id": harness.runtime.run_id,
        "run_dir": str(harness.run_dir),
        "task": harness.runtime.state.task,
        "task_kind": harness.runtime.state.task_kind.value,
        "status": result.status.value,
        "stop_reason": result.stop_reason.value,
        "success": result.success,
        "deliverable": result.deliverable,
        "committed_paths": sorted({op.path for op in harness.runtime.state.ops if op.state.value == "COMMITTED"}),
        "evidence": evidence,
        "steps_used": harness.runtime.state.budget.steps_used,
        "tool_calls_used": harness.runtime.state.budget.tool_calls_used,
        "tokens": {
            "input": harness.runtime.state.budget.input_tokens,
            "output": harness.runtime.state.budget.output_tokens,
        },
        "checkpoints": len(sorted(harness.runtime.checkpoints.dir.glob("ckpt-*.json"))),
        "audit_events": len(harness.runtime.audit.timeline(harness.runtime.run_id)),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_timeline(harness, out / "audit_timeline.txt")
    print("[llm] deliverable:", json.dumps(result.deliverable, ensure_ascii=False))
    print("[llm] diff:\n" + diff)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("without-llm", help="deterministic understand + fix scenarios").set_defaults(func=cmd_without_llm)
    sub.add_parser("audit", help="run with a denial, an approval and a full audit trail").set_defaults(func=cmd_audit)
    sub.add_parser("checkpoint-start", help="first process: stop before an unapproved write").set_defaults(
        func=cmd_checkpoint_start
    )
    sub.add_parser("checkpoint-resume", help="second process: resume and finish").set_defaults(
        func=cmd_checkpoint_resume
    )
    llm = sub.add_parser("with-llm", help="run the fix task against a real OpenAI-compatible API")
    llm.add_argument("--base-url", required=True, help="OpenAI-compatible base URL")
    llm.add_argument("--model", required=True, help="model id served by that endpoint")
    llm.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key")
    llm.set_defaults(func=cmd_with_llm)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
