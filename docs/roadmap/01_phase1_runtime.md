# Phase 1 — Reliable Research Runtime（冻结）

> 状态：已交给 Claude Code。**不要根据后续阶段重写当前实现。** 本文件是此前已交付开发指南的归档摘要，不是原指南逐字副本；如有差异，以此前交给 Claude Code 的完整指南及现有实现为准。

## 目标与边界

构建轻量、可恢复、跨 Harness 的自主科研实验 Runtime，重点为 Loop Engineering，不做 Memory Engineering。Orca 优先负责 Agent 启动、会话、通信、Worktree、Worker 与任务委派；Runtime 负责状态机、预算、GPU 调度、验证与决策执行；Runner 负责实际进程、日志、指标及产物。

环境：Ubuntu 24.04；当前 i9-10900X、64 GiB RAM、RTX 3070 Ti 8 GB、RTX A2000 Laptop 8 GB；无 NVLink、异构 PCIe；MacBook Pro M2 Max 可远程控制。运行时必须探测资源，不硬编码配置。第一阶段不实现分布式集群。

## Agent 角色与配置

| 角色 | 职责 | 建议 Harness（可替换） |
|---|---|---|
| Coordinator | 假设、计划、结果解释、下一步决策 | Claude Code |
| Engineer | 修改代码、测试、提交实验 | DSH / OpenCode |
| Reviewer | 独立审查、异常与关键方案验证 | Codex 或其他授权 Harness |

角色、Harness、模型、Prompt、工具权限、触发条件、预算由配置决定；允许两个角色使用同一 Harness 但独立上下文。默认最多两个同时活跃的 LLM Agent、一个 GPU 实验。Reviewer 按需触发；Runner 为确定性程序。不得自动使用未经授权的模型或付费服务。

## 状态机

```text
INITIALIZE → BASELINE → HYPOTHESIZE → IMPLEMENT → VALIDATE
→ QUEUE_EXPERIMENT → EXECUTE → EVALUATE → REVIEW (optional)
→ DECIDE → NEXT_ITERATION / STOP
```

- Baseline：冻结代码版本、参数、数据、模型、指标和环境。
- Hypothesize：结构化输出 hypothesis_id、problem、proposed_change、expected_improvement、expected_risks、experiment_plan、acceptance_criteria。
- Implement：独立 Worktree、Git Commit、最小测试、ExperimentSpec；不修改受保护基线。
- Validate：语法、导入、Shape、单元测试、数值检查、资源检查；失败不得进入高成本实验。
- Execute：Scheduler 执行，机器可读结果，不由 Agent 长期持有实验进程。
- Evaluate：确定性指标与约束验证；LLM 可解释但不可覆盖测量值。
- Decide：ACCEPT / REJECT / RETRY / REVISE / BRANCH / STOP / NEEDS_HUMAN；Runtime 校验合法性、预算和权限。保留失败记录与候选分支。

停止条件：迭代数、GPU 时间、墙钟、Agent 调用次数、可获取的 Token/费用、连续失败数、重试次数、目标指标、停滞、人工暂停/终止。未知用量标记 unavailable，不虚构数据；确定性错误不得无限重试。支持 pause/resume/stop。

## Orca 集成

首选官方 CLI JSON 输出，先探测实际安装版本及支持能力。参考原指南：`orca status --json` 和 `orca skills get orchestration --full`，执行前核对当前版本是否支持。优先复用 Run、Task、Dispatch、Worker、Mailbox、Worktree，不重复实现其 GUI 或控制平面。不得假设旧命令有效。

内部抽象（不是 Orca 原生 API 声明）：

```text
discover_capabilities, create_run, dispatch_task, get_task_status,
receive_result, send_message, cancel_task, release_worker, recover_dispatch
```

持久化 Run/Task/Dispatch/Iteration ID 映射；结果先持久化再确认消息，支持去重与恢复。逐个验证 DSH、Claude Code、Codex、OpenCode 的启动、Worker、注入、结果回传、恢复、取消及崩溃处理。若不支持 supervised worker，则采用经过验证的 CLI Adapter 或人工 Handoff。不能仅解析终端最后一行判定成功。

Adapter 声明 `supports_structured_output`、`supports_resume`、`supports_cancel`、`supports_worker_dispatch`、`supports_usage_reporting`。优先 MockAdapter、OrcaAdapter、Claude Code CLI Adapter；其他独立 Adapter 按需。

## GPU Scheduler

Priority Queue + Resource Discovery + Atomic GPU Reservation + Process Runner + Monitor + Timeout/Cancel + Recovery。NVML 与系统接口探测；GPU UUID；默认整卡独占；双 GPU 原子申请；同时检查显存、RAM、CPU、Benchmark 独占约束。CUDA_VISIBLE_DEVICES 是设备选择而非强隔离。使用进程组或 systemd/cgroups 清理全部子进程，确认退出再释放锁。第一阶段不做抢占、Time Slicing、学习调度和复杂 Backfill。

## Experiment 协议与持久化

ExperimentSpec：schema_version、experiment_id、run_id、iteration_id、hypothesis_id、git_commit、worktree、argv、cwd、environment、GPU/RAM 需求、timeout、benchmark 参数、expected metrics、artifact directory。

ExperimentResult：experiment_id、status、exit_code、start/end/elapsed、实际环境、metrics、peak_vram、peak_ram、stdout/stderr、artifacts、failure_reason。

采用 Pydantic/JSON Schema；ID 幂等；启动结果未知时先对账，不盲目重跑。SQLite WAL：Runs、Iterations、Hypotheses、Agent Tasks、Experiments、Metrics、Decisions、Events、Resource Reservations。大文件存文件系统。这里只保存 Runtime 状态，不做 RAG、向量库、知识图谱、Latent Memory、自更新 Skills。

## Benchmark 与安全

固定输入、权重 Hash、seed、batch、分辨率、帧数、采样器、步数、warmup 与 repeat。记录 E2E、Kernel latency、throughput、peak VRAM/RAM、功率/温度/频率、数值误差、任务质量。CUDA 计时正确同步；视频质量允许人工 Gate。所有硬性约束通过后才能 ACCEPT。

隔离 Agent 实验目录与可信 Runtime 状态；工作目录白名单、argv 验证、环境变量过滤、凭据隔离、超时与资源限制、保护分支、高风险人工审批。Worktree 不是安全沙箱，需要强隔离时使用独立用户/OS Sandbox。Engineer 不可修改评价标准、测试集、权限、预算。

## 接口与技术栈

CLI：`init`, `doctor`, `run`, `status`, `pause`, `resume`, `stop`, `experiment list/submit/inspect`, `report`。Doctor 验证 Orca 版本、Harness capability、GPU/NVML、DB、Git、执行权限。MCP/REST 为后续薄适配层，不阻碍 MVP。

Python 3.11+、asyncio、SQLite WAL、Pydantic、Typer、nvidia-ml-py、psutil、pytest、uv 为建议栈。无需 Redis/Kubernetes/Celery/Ray/复杂前端。建议模块：core、adapters、scheduler、experiments、storage、cli、prompts、tests、examples、docs。

## 原定里程碑

| M | 内容 |
|---|---|
| M0 | 检查环境、Orca、ADR 与兼容性矩阵 |
| M1 | 确定性状态机、Mock、SQLite、CLI、恢复和预算 |
| M2 | 真实进程、GPU 锁、监控、超时、取消、指标、产物 |
| M3 | OrcaAdapter、真实跨 Harness 闭环 |
| M4 | 崩溃、重复消息、OOM、额度耗尽、超时、取消恢复 |
| M5 | 小型 CUDA/PyTorch 算子优化实例，然后才考虑 H3 |

## 验收

- 无 LLM/GPU 运行 Mock Loop 至少三轮；替换 Harness 无需修改核心 Loop。
- 至少一次真实 Orca 跨 Harness Handoff；未具备环境则明确标记未验证，Mock 不等同于兼容。
- 单 GPU 互斥、双 GPU 无死锁、超时清理子进程、重启恢复或明确标记中断、幂等提交。
- Engineer 不可自动改评价标准；预算自动停止；失败不误判成功；每个实验可追溯 Git、日志、指标。
- 不依赖长期 Memory。

每个里程碑提交可运行代码、测试结果、使用说明、限制、Commit 与未验证假设。先检查当前仓库，不假设为空；不只输出设计。**后续 Phase 2–6 不属于本阶段验收范围。**

## 参考

- https://github.com/stablyai/orca
- https://orca.dev/docs/cli/orchestration
- https://orca.dev/docs/cli/reference
- https://orca.dev/docs/agents/supported
- https://github.com/stablyai/orca/blob/main/skill-guides/orchestration.md
