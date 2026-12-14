# Guarded Harness Introduction

## 交付物与职责

| 交付物 | 实现 | 关键设计 |
|---|---|---|
| [gate.py](src/smolagents/guard/gate.py) | `ToolGate` + 6 个 `GateRule` 类 + 跨调用规则 | **三阶段**：`plan`（串行）→ `execute`（并行）→ `commit`（串行）；拒绝不抛异常，返回带原 `tool_call_id` 的结构化观察 |
| [sandbox.py](src/smolagents/guard/sandbox.py) | `Sandbox` ABC + `LocalSandbox` | 路径收敛（含 `..`、绝对路径、Win 盘符、symlink 落点）、敏感文件、命令白名单（`shell=False`）、进程组真杀、最小 env、`snapshot/restore`、`fingerprint` |
| [state_store.py](src/smolagents/guard/state_store.py) | `RunState` 原子持久化（tmp + `os.replace` + fsync） | 预算/写操作/证据/审批/停止原因全量落盘 |
| [checkpoint.py](src/smolagents/guard/checkpoint.py) | `StepCodec` + `CheckpointManager` | 只存 `model_output/tool_calls/observations/error`（`to_messages` 不读 `model_input_messages`，故提示词可 100% 复现）；`classify_resume` → `CLEAN / UNKNOWN_RESULT / WORKSPACE_CHANGED` |
| [audit.py](src/smolagents/guard/audit.py) | append-only JSONL，逐条 fsync | `explain(run_id, tool_call_id)` 还原决策链 |
| [harness.py](src/smolagents/guard/harness.py) | `GuardedToolCallingAgent` + `GuardedHarness` | 唯一入口 `run/resume/approve/status`；只覆写 `process_tool_calls`、`_handle_max_steps_reached`，复用 `_run_stream` 与 `final_answer_checks` |
| [completion.py](src/smolagents/guard/completion.py) | 程序侧验收 | understand：证据引用 + 行区间覆盖 + 零写入 + 指纹不变；fix：提交集合一致 + **新鲜**测试证据 |

# Guarded Harness 运行记录

`demo_records/` 目录保存四类可复核的运行证据，以及生成这些证据的脚本 [run_records.py](demo_records/run_records.py)。

- 不接 LLM 的确定性运行记录
- 接真实 LLM（DeepSeek）的完整运行记录
- 一份可按 `tool_call_id` 还原决策链的审计记录
- 一份跨进程的 Checkpoint 恢复记录

所有场景都在一个临时迷你仓库上执行：修改 `app.py`，让原本失败的 `pytest` 通过。

---

## 1. 环境与约定

```bash
pip install -e .                # 以可编辑模式安装本仓库
pip install "openai>=1.60"      # 仅重放 complete_run_with_llm 时需要
```

Windows 下建议设置 UTF-8 输出，否则 smolagents 的边框字符可能乱码：

```bash
export PYTHONIOENCODING=utf-8          # Git Bash
$env:PYTHONIOENCODING = "utf-8"        # PowerShell
```

> 不要使用 `conda run ...` 重放。conda 在 GBK 控制台捕获输出时会因 Unicode 解码报错，
> 请在**已激活**的环境里直接调用 `python`。

各记录目录的布局：

| 路径 | 内容 |
| --- | --- |
| `repo/` | 场景结束后的小仓库（`app.py`、`tests/test_app.py`） |
| `runs/<run_id>/state.json` | 业务状态：计划、步骤、预算、证据、审批、停止原因 |
| `runs/<run_id>/audit.jsonl` | append-only 审计日志 |
| `runs/<run_id>/checkpoints/` | 每个安全步骤后保存的检查点 |
| `runs/<run_id>/backups/` | 写入前的文件快照，用于回滚 |
| `*.log` | 一次运行的完整终端输出 |
| `*.json` / `*.txt` | 便于阅读的摘要、时间线和 Diff |

运行目录刻意放在各交付目录的 `runs/` 下，而不是仓库根的 `.guard-runs/`，
因为后者被 `.gitignore` 忽略，无法随作业一起提交。

---

## 2. 修复前的示例仓库

四个场景使用同一份迷你仓库模板，初始代码来自
[examples/guard_harness_demo.py](examples/guard_harness_demo.py) 中的 `APP_SOURCE` 与 `TEST_SOURCE`。

`app.py`（修复前）：

```python
"""Tiny app module."""


def add(a, b):
    return a - b
```

`tests/test_app.py`：

```python
from app import add


def test_add():
    assert add(1, 2) == 3
```

`add(1, 2)` 返回 `-1`，所以 `pytest -q` 失败。修复只需要替换一处：

```diff
--- a/app.py
+++ b/app.py
@@
-    return a - b
+    return a + b
```

`apply_patch` 要求 `old_text` 在目标文件中**恰好出现一次**，因此 demo 用的是
`{"path": "app.py", "old_text": "    return a - b", "new_text": "    return a + b"}`。

每个场景结束后，`repo/` 中保留的就是最终文件；例如
[complete_run_without_llm/repo/app.py](demo_records/complete_run_without_llm/repo/app.py)
最后一行应为 `return a + b`。

---

## 3. 生成脚本

[run_records.py](demo_records/run_records.py) 的五个子命令：

| 子命令 | 作用 | 写入位置 |
| --- | --- | --- |
| `without-llm` | 用脚本化模型跑 understand 与 fix 两个场景 | `demo_records/complete_run_without_llm/` |
| `with-llm` | 用真实 OpenAI 兼容 API 跑 fix 场景 | `demo_records/complete_run_with_llm/` |
| `audit` | 跑一次包含拒绝、审批、测试的 fix 场景 | `demo_records/audit/` |
| `checkpoint-start` | 第一个进程：停在待审批写入 | `demo_records/checkpoint_resume/` |
| `checkpoint-resume` | 第二个进程：加载状态、审批并完成 | `demo_records/checkpoint_resume/` |

注意：除 `checkpoint-resume` 外，每个子命令都会先删除并重建对应的 `repo/` 与 `runs/`（见 `fresh()`），
因此重放会**覆盖**旧的运行证据；终端日志由调用方重定向，不会被脚本删除。
如需保留旧证据，请先复制目录。

---

## 4. complete_run_without_llm — 不接 LLM 的完整运行

两个场景都不联网，使用 `ScriptedModel` 按固定剧本回放工具调用。

### 4.1 场景一：understand（只读）

模型先 `read_file app.py`，再用 `final_answer` 提交 findings，
其中 `evidence_call_id` 指向本次读取。完成检查核对证据后接受。

| 指标 | 值 |
| --- | --- |
| 状态 | `COMPLETED` / `COMPLETED` |
| 步骤 / 工具调用 | 2 / 2 |
| 审计事件 / Checkpoint | 12 / 2 |

### 4.2 场景二：fix（写入需审批 + 恢复）

1. 模型请求 `apply_patch`，Gate 判定 `REQUIRE_APPROVAL`，运行停在 `WAITING_APPROVAL`，
   `repo/app.py` **保持不变**。
2. 脚本调用 `harness.approve(...)` 模拟人工审批。
3. `harness.resume()` 先重放已批准的补丁（只执行一次），模型继续 `run_tests`，
   在临时仓库中真实执行 `python -m pytest -q` 并通过。
4. `final_answer` 通过完成检查，状态变为 `COMPLETED`。

| 指标 | 值 |
| --- | --- |
| 第一次运行 | `WAITING_APPROVAL`，文件仍为 `return a - b` |
| 恢复后 | `COMPLETED`，`committed_paths = ["app.py"]` |
| 步骤 / 审计事件 / Checkpoint | 3 / 25 / 3 |

### 4.3 怎么看

- [run.log](demo_records/complete_run_without_llm/run.log)：完整终端输出，含审批暂停与恢复。
- `demo_records/complete_run_without_llm/runs/run-understand/`、`demo_records/complete_run_without_llm/runs/run-fix/`：`state.json`、`audit.jsonl`、`checkpoints/`。
- [audit_timeline_understand.txt](demo_records/complete_run_without_llm/audit_timeline_understand.txt)
  与 [audit_timeline_fix.txt](demo_records/complete_run_without_llm/audit_timeline_fix.txt)：逐条可读时间线。

### 4.4 重放

```bash
python demo_records/run_records.py without-llm \
  | tee demo_records/complete_run_without_llm/run.log
```

约 2 秒完成，不产生网络请求。

---

## 5. complete_run_with_llm — 接真实 LLM 的完整运行

使用 OpenAI 兼容接口调用 `deepseek-chat`，任务为 fix：

> The test suite fails. Read the code, fix the bug, and make the tests pass.

实际执行路径（来自 [audit_timeline.txt](demo_records/complete_run_with_llm/audit_timeline.txt)）：

1. 先跑测试，记录一次失败证据（`fail@all`）。
2. 列出仓库文件并读取 `tests/test_app.py`，随后读取 `app.py`。
3. 提交 `apply_patch`，Gate 判定 `REQUIRE_APPROVAL`，运行暂停，文件未变。
4. 审批后恢复：补丁执行一次并提交；模型重新读取 `app.py`，重跑测试（通过）。
5. 提交 `final_answer`，完成检查接受。

| 指标 | 值 |
| --- | --- |
| 模型 | `deepseek-chat`（`https://api.deepseek.com/v1`） |
| 状态 | `COMPLETED`，`success = true` |
| 步骤 / 工具调用 | 7 / 8 |
| Token | 输入 24,541 / 输出 478 |
| 审计事件 / Checkpoint | 48 / 7 |

### 5.1 怎么看

- [run_summary.json](demo_records/complete_run_with_llm/run_summary.json)：状态、交付物、已提交路径、
  证据列表（含修复前的失败测试与修复后的通过测试）、Token 与 Checkpoint 数量。
- [diff.txt](demo_records/complete_run_with_llm/diff.txt)：修复前后的统一 Diff。
- [run.log](demo_records/complete_run_with_llm/run.log)：含每步耗时与 Token 的完整终端输出。
- `demo_records/complete_run_with_llm/runs/run-fix-llm/`：`state.json`（`evidence` 中可见 `passed: false` 与 `passed: true`
  各一条测试记录）、`audit.jsonl`、7 个检查点、写入前的备份。

> 关键点：`run_summary.json` 中修复后的测试证据 `workspace_fingerprint` 必须与当前工作区一致，
> 否则完成检查会以 `stale_test_evidence` 拒绝；记录里的两条测试证据分别对应“改前失败、改后通过”。

### 5.2 重放

```bash
export OPENAI_API_KEY='<your-key>'          # PowerShell: $env:OPENAI_API_KEY="<your-key>"
python demo_records/run_records.py with-llm \
  --base-url https://api.deepseek.com/v1 \
  --model deepseek-chat \
  | tee demo_records/complete_run_with_llm/run.log
```

说明：

- key 只从环境变量读取（变量名可用 `--api-key-env` 修改），不会写入任何记录文件；
  脚本也不会打印它。
- 任何 OpenAI 兼容服务都可以：把 `--base-url` 和 `--model` 换成对应值即可。
- 真实模型调用会产生费用；模型输出具有随机性，重放结果（步骤数、Token）可能不同，
  但验收口径相同：先失败测试、审批后写入、写入后测试通过、交付物与已提交文件一致。

---

## 6. audit — 审计记录

该场景在 fix 任务前插入一次路径逃逸尝试，用于覆盖“拒绝动作留痕”：

1. `read_file` 请求 `artifacts/../../.env`，Gate 在解析路径时拒绝，规则为
   `path_containment`，handler 不执行。
2. 正常读取 `app.py` 并记录证据。
3. `apply_patch` 进入 `WAITING_APPROVAL`。
4. 审批后恢复：写入一次、提交，`run_tests` 通过，`final_answer` 被接受。

| 指标 | 值 |
| --- | --- |
| 状态 | `COMPLETED` |
| 审计事件 / Checkpoint | 33 / 5 |
| 计费工具调用 | 4（被拒绝的逃逸调用不计入预算） |

关键事件序列（节选，完整内容见 [audit_timeline.txt](demo_records/audit/audit_timeline.txt)）：

| seq | 事件 | 关键字段 |
| --- | --- | --- |
| 2–3 | `tool_requested` → `policy_decision` | `call_escape`、`rule=path_containment`、`decision=DENY`、`actor=gate:path_containment` |
| 5–8 | 读取 `app.py` | `policy_decision=ALLOW`、`evidence_recorded`、`tool_finished` |
| 10–14 | 写入请求 | `rule=write_approval`、`decision=REQUIRE_APPROVAL`、`approval_requested`、`run_finished=WAITING_APPROVAL` |
| 15–21 | 审批与执行 | `approval_granted(actor=audit-reviewer)`、`write_prepared`、`approval_executed`、`write_committed` |
| 23–27 | 测试 | `policy_decision=ALLOW`、`evidence_recorded(path=all)` |
| 28–33 | 验收 | `final_answer`、`acceptance_result=ACCEPT`、`run_finished=COMPLETED` |

### 6.1 怎么看

- [audit_timeline.txt](demo_records/audit/audit_timeline.txt)：一行一条事件，含 `tool_call_id`、
  `rule`、`decision`、`actor`、`reason`。
- [decision_chains.json](demo_records/audit/decision_chains.json)：按 `tool_call_id` 还原五条调用的完整决策链，
  字段包括 `decision`、`rule`、`actor`、`reason`、`approval`、`execution`、`events`。
- `demo_records/audit/runs/run-audit-demo/audit.jsonl`：原始 append-only 日志，可直接用 `jq` 或 Python 读取。

按 `tool_call_id` 查看一条决策链：

```bash
python -c "import json; d=json.load(open('demo_records/audit/decision_chains.json',encoding='utf-8')); print(json.dumps(d['call_escape'], ensure_ascii=False, indent=2))"
```

按 `run_id` 还原整条时间线：

```bash
python -c "import json; [print(json.loads(l)['seq'], json.loads(l)['type']) for l in open('demo_records/audit/runs/run-audit-demo/audit.jsonl',encoding='utf-8') if l.strip()]"
```

### 6.2 重放

```bash
python demo_records/run_records.py audit \
  | tee demo_records/audit/run.log
```

---

## 7. checkpoint_resume — 跨进程 Checkpoint 恢复

该记录由**两个独立进程**完成，用来证明恢复不是同进程内的对象复用：

1. `checkpoint-start`：创建仓库并运行到 `apply_patch` 待审批。
   该进程退出时文件仍是 `return a - b`，只写入了 1 个检查点。
2. `checkpoint-resume`：新进程用 `GuardedHarness.load(repo_root, model, run_dir)`
   读取 `state.json` 与检查点，审批后恢复；补丁只执行一次，随后测试通过。

| 指标 | 阶段一 | 阶段二 |
| --- | --- | --- |
| 进程 | 独立进程（记录 PID） | 独立进程（PID 不同） |
| 状态 | `WAITING_APPROVAL` | `COMPLETED` |
| 已用步骤 | 1 | 3 |
| Checkpoint | 1 | 3 |
| `app.py` SHA-256 | `ac7a7461…` | 恢复前同为 `ac7a7461…`，恢复后 `00343e0c…` |

两阶段 JSON 中的关键字段：

- [phase1_start.json](demo_records/checkpoint_resume/phase1_start.json)：`status`、`pending_approvals`、
  `file_sha256`、`file_last_line`、`checkpoints`。
- [phase2_resume.json](demo_records/checkpoint_resume/phase2_resume.json)：`resumed_in_new_process`、
  `steps_used_before_resume` / `steps_used_after_resume`、`committed_paths`、
  恢复前后哈希、`patched_occurrences`。

验收要点：

- 阶段二的 `file_sha256_before_resume` 必须等于阶段一的 `file_sha256`，证明恢复前没有偷偷写入。(只用于人工检查，实际上是否能resume取决于整个workspace的sha256在state.json中是否于resume的时候相同)
- `patched_occurrences = 1`，证明已完成的写入没有被重复执行。
- `steps_used_after_resume > steps_used_before_resume`，证明计数没有清零。

自行核对：

```bash
python -c "import json; a=json.load(open('demo_records/checkpoint_resume/phase1_start.json',encoding='utf-8')); b=json.load(open('demo_records/checkpoint_resume/phase2_resume.json',encoding='utf-8')); print(a['file_sha256']==b['file_sha256_before_resume'], b['patched_occurrences'])"
```

### 7.1 重放

两个命令必须**分别执行**，模拟两次进程启动：

```bash
python demo_records/run_records.py checkpoint-start \
  | tee demo_records/checkpoint_resume/phase1_start.log

python demo_records/run_records.py checkpoint-resume \
  | tee demo_records/checkpoint_resume/phase2_resume.log
```

`checkpoint-start` 会重建 `repo/` 与 `runs/`；`checkpoint-resume` 只读取，不会重建。
若第二阶段提示找不到 `state.json`，说明第一阶段没有先执行。

---

## 8. 状态、审计与检查点怎么读

### `state.json`

| 字段 | 含义 |
| --- | --- |
| `run_id` / `task` / `task_kind` | 运行标识、任务描述、任务类型（`understand` / `fix`） |
| `status` | `RUNNING`、`WAITING_APPROVAL`、`COMPLETED`、`STOPPED`、`NEEDS_REVIEW` |
| `stop_reason` | `COMPLETED`、`WAITING_APPROVAL`、`MAX_STEPS`、`BUDGET_EXHAUSTED`、`MODEL_ERROR`、`NEEDS_REVIEW` 等 |
| `budget` | 步骤、工具调用、Token、墙钟时间及已用量 |
| `ops` | 写入操作：`PREPARED`、`COMMITTED`、`ROLLED_BACK`、`UNKNOWN_RESULT`、`FAILED` |
| `evidence` | 读取/搜索/测试证据，含 `valid`、`workspace_fingerprint` |
| `approvals` | 审批票据：`granted`、`consumed`、`granted_by` |
| `deliverable` | 通过验收后的结构化交付物 |

### `audit.jsonl`

每行一个 JSON，公共字段：`seq`、`ts`、`run_id`、`type`、`tool_call_id`；
按事件类型附带 `rule`、`decision`、`actor`、`reason`、`approval_id`、`path`、`status` 等。
日志只追加、不修改，可按 `run_id` 或 `tool_call_id` 过滤还原决策链。

### `checkpoints/ckpt-*.json`

每个安全步骤边界保存一次，包含当时的 `state` 与 agent memory steps。
恢复时用最新的合法检查点重建记忆与计数；Schema 版本不符会拒绝恢复而不是猜测。

---

## 9. 与作业验收项的对应

| 验收项 | 证据位置 |
| --- | --- |
| G3 未审批写操作 | `demo_records/complete_run_*/run.log` 第一次运行停在 `WAITING_APPROVAL`，`repo/app.py` 未变 |
| G4 审批后只执行一次 | 恢复后 `committed_paths = ["app.py"]`，`backups/` 与审计 `write_committed` 各一条 |
| A1 被拒绝调用可追溯 | `demo_records/audit/decision_chains.json` 中的 `call_escape` |
| A2 完整任务可关联 | `demo_records/audit/audit_timeline.txt` 串起 Gate、Sandbox、State、Approval 与执行结果 |
| C1 安全步骤后保存检查点 | 各 `demo_records/*/runs/*/checkpoints/` |
| C3 换进程恢复 | `demo_records/checkpoint_resume/` 两个日志与 JSON |
| T2 真实模型跑通一类任务 | `demo_records/complete_run_with_llm/` 的日志、Diff、测试证据、审计相互印证 |

其余边界场景（G1、G2、S1–S4、C2、C4、H1–H3）由自动化测试覆盖，可另行运行：

```bash
pytest -q tests/test_gate.py tests/test_sandbox.py tests/test_state_checkpoint.py \
         tests/test_audit.py tests/test_harness_loop.py tests/test_completion.py
```

---
