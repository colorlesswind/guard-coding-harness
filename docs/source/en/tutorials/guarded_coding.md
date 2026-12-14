# Guarded coding harness

`smolagents.guard` adds a recoverable **Guarded Coding Harness** on top of
[`ToolCallingAgent`]. The model keeps deciding; the program owns the gate, the
execution boundary, the state, the audit trail, recovery and the final
acceptance check. Two repository tasks are supported: *code understanding* and
*test fixing*.

Nothing in `agents.py`, `tools.py` or `models.py` is modified: the harness is a
subclass plus a set of collaborating components.

## Why

A plain tool-calling loop trusts the model for everything: which tools exist,
what the arguments mean, whether a write happened, whether the task is done.
The harness keeps the model's autonomy but makes each of those steps verifiable:

| Concern | Owner |
| --- | --- |
| Which tool to call next | model |
| Whether the call is allowed | `gate.ToolGate` |
| Where the call may touch disk / spawn processes | `sandbox.Sandbox` |
| What has happened so far | `state_store.StateStore` |
| What is safe to resume from | `checkpoint.CheckpointManager` |
| Who decided what, and why | `audit.AuditLog` |
| Whether the task is actually finished | `completion.CompletionGate` |

## Quick start

```python
from smolagents import InferenceClientModel
from smolagents.guard import GuardedHarness, TaskKind

harness = GuardedHarness.create(
    repo_root="/path/to/repo",
    model=InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct"),
    task_kind=TaskKind.FIX,
)

result = harness.run("Make the test suite pass.")
if result.status.value == "WAITING_APPROVAL":
    harness.approve(result.pending_approvals[0]["approval_id"], actor="me")
    result = harness.resume()

print(result.success, result.stop_reason, result.deliverable)
```

A deterministic, scripted-model demo lives in
[`examples/guard_harness_demo.py`](https://github.com/huggingface/smolagents/blob/main/examples/guard_harness_demo.py).

## The three-phase gate

Every tool call goes through `ToolGate`, which runs in three phases so that
parallel execution stays deterministic:

1. **plan** (serial) — validate arguments, apply the rules, reserve budget,
   snapshot the files a write will touch and record the operation as
   `PREPARED` *before* anything is executed.
2. **execute** (parallel) — only calls that were allowed reach a handler; a
   handler failure becomes an observation instead of aborting the step.
3. **commit** (serial) — commit or roll back the write group, record evidence
   and emit the ordered audit trail.

Rules, in order: `argument_schema`, `task_kind`, `write_scope`,
`command_policy`, `already_applied`, `write_approval`, then the serial
`budget`/`repeat_action` checks, and finally the cross-call
`final_answer_alone`, `concurrent_write_conflict` and `step_io_conflict` rules.

A denied call never reaches a handler. It returns a structured observation that
keeps the original `tool_call_id`:

```json
{
  "ok": false,
  "tool_call_id": "call_3",
  "decision": "DENY",
  "rule": "path_containment",
  "reason": "path escapes the workspace: '../.env' ...",
  "hint": "adjust the call and try again",
  "remaining": {"tool_calls": 12, "steps": 7}
}
```

## Strict write groups

All writes in one step form a single atomic group. If any of them fails, the
others are rolled back from sidecar backups and every observation says so. The
workspace therefore never ends a step half-modified, which is what makes the
final acceptance check meaningful.

```
PREPARED ──► executed ──┬─► COMMITTED          (whole group succeeded)
                        └─► ROLLED_BACK        (another write failed)
                            UNKNOWN_RESULT     (restore hash mismatch → needs review)
```

## Recovery

| Layer | Trigger | Mechanism |
| --- | --- | --- |
| 1 | tool or gate failure | `AgentError` becomes an observation, the model retries |
| 2 | rejected final answer | `final_answer_checks` rejects with a rule and a reason |
| 3 | approval | the run pauses in `WAITING_APPROVAL` |
| 4 | new process | `GuardedHarness.load(...)` + `resume()` |

`resume()` verifies the workspace fingerprint and the write states before doing
anything:

* clean → approved-but-unconsumed writes are executed once by the program, the
  conversation history is rebuilt from the checkpoint, and the loop continues;
* `PREPARED`/`UNKNOWN_RESULT` ops → `NEEDS_REVIEW`, never replayed automatically;
* fingerprint changed → `NEEDS_REVIEW`, old evidence and approvals are stale.

`model_input_messages` is intentionally not persisted: `ActionStep.to_messages()`
only reads `model_output`, `tool_calls`, `observations` and `error`, so restoring
those reproduces the exact prompt. `replay(detailed=True)` on a restored run will
show empty input messages.

## Acceptance

The final answer must be a JSON deliverable that the program can verify against
recorded evidence.

For `understand`:

* every finding cites an `evidence_call_id` from a successful `read_file` call
  whose line window overlaps the finding;
* the path must exist inside the workspace and the range must be within the file;
* no write may have been committed, and the workspace fingerprint must be
  unchanged since the run started.

For `fix`:

* the recorded commits must equal `changed_files` exactly;
* a passing `run_tests` evidence must exist whose fingerprint still matches the
  current workspace — otherwise it is invalidated and the tests must be rerun.

## Known limits

* The default `LocalSandbox` is a policy + process boundary, not a security
  sandbox. For untrusted code, provide a `Sandbox` implementation backed by a
  container.
* `RepeatActionRule` limits identical calls per run (`max_identical_calls`,
  default 2) to break loops; tune it per profile.
* The step budget is enforced by the core `max_steps`, tool-call and token
  budgets by the runtime; both map to explicit `StopReason` values.
* Image-bearing steps are rejected by the step codec rather than silently
  dropped.
