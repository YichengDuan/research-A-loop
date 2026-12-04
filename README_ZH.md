# ResearchLoop

[English](README.md) | [简体中文](README_ZH.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)
[![许可证: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![协议: ACP & Orca](https://img.shields.io/badge/agents-ACP%20%7C%20Orca-0A7EA4.svg)](docs/compatibility.md)
[![基准测试: rlbench-1 & rlbench-2](https://img.shields.io/badge/benchmarks-rlbench--1%20%7C%20rlbench--2-2EA44F.svg)](benchmarks/rlbench2/README.md)
[![Trace Viewer: 只读可视化](https://img.shields.io/badge/UI-Trace%20Viewer-6E40C9.svg)](docs/roadmap/N1_trace_viewer.md)

**ResearchLoop 让多个 AI 智能体提出假设、修改代码、独立复审。** 运行时管理 GPU、实验预算和固定评估程序，保存每轮测量和决策，支持中断后续跑。

[v0.2.0 发布说明](https://github.com/YichengDuan/research-A-loop/releases/tag/v0.2.0) · [English use cases](docs/use-cases/README.md) · [中文使用案例](docs/use-cases/README_ZH.md)

## 使用案例

四个案例演示 ResearchLoop 的操作和判断过程。数字只描述示例运行，不能据此推断普遍性能或得出学术结论。中英文教程共用英文日志、证据和写作样稿。

| 练习 | 可以动手核查的内容 | 教程 |
|---|---|---|
| 早停回放 | 检查提前停止会漏掉哪些已采纳的改动。 | [English](docs/use-cases/README.md#stop-a-search) · [简体中文](docs/use-cases/README_ZH.md#什么时候该停止搜索) |
| 训练代码比较 | 复算同种子、等时长的配对结果。 | [English](docs/use-cases/README.md#compare-training-code) · [简体中文](docs/use-cases/README_ZH.md#训练代码改完后要不要保留) |
| 英文写作示范 | 从样稿追溯到原始测量，检查参照对象是否一致。 | [English](docs/use-cases/README.md#draft-a-paper) · [简体中文](docs/use-cases/README_ZH.md#怎样从实验记录写出可核查的英文初稿) |
| 植物物候示范 | 比较留出集误差，练习区分预测改善和生物学解释。 | [English](docs/use-cases/README.md#predict-spring-green-up) · [简体中文](docs/use-cases/README_ZH.md#冷量能解释森林返青吗) |

---

## 目录

- [为什么需要 ResearchLoop？](#为什么需要-researchloop)
- [系统架构](#系统架构)
- [Trace Viewer 可视化界面（Phase N1）](#trace-viewer-可视化界面phase-n1)
- [项目迭代路径（Phase 1 → Phase 12）](#项目迭代路径phase-1--phase-12)
- [适用边界、设计权衡与工程细节](#适用边界设计权衡与工程细节)
- [快速开始](#快速开始)
- [接入真实 Agent（ACP 与 Orca）](#接入真实-agentacp-与-orca)
- [基准测试套件（`rlbench-1` 与 `rlbench-2`）](#基准测试套件rlbench-1-与-rlbench-2)
- [CLI 命令速查](#cli-命令速查)
- [测试方法](#测试方法)
- [仓库结构](#仓库结构)
- [引用方式](#引用方式)
- [致谢与参考来源](#致谢与参考来源)
- [许可证](#许可证)

---

## 为什么需要 ResearchLoop？

自主代码优化 Agent 改代码很快，但如果没有可信的运行时边界，在真实科研/系统优化场景下很容易出现：
- **刷指标（Metric Gaming）**：偷偷放宽精度约束或修改评测脚本；
- **把噪声当收益**：单次测量“严格更优即保留”的贪心策略会在波动中不断累积假阳性；
- **状态丢失与孤儿进程**：超时、OOM 或主控崩溃后残留占用 GPU 的子进程；
- **隐藏正确性缺陷**：例如 CUDA 异步计时遗漏、跨调用流（stream）数据竞争等快速单次校验漏检的问题。

ResearchLoop 将**提案权**（LLM 角色）与**执行及裁决权**（可信 Runtime + 调度器 + 统计证据控制器）彻底解耦，并按需提供硬件世界模型、因果假设图、可证伪科研记忆、带独立闸门的递归自改进，以及独立的只读 Trace Viewer 可视化界面。

---

## 系统架构

```mermaid
flowchart LR
  B[冻结基线] --> H[Coordinator: 提出假设]
  H --> I{实现候选}
  I -->|param_file 快速通道| V[Diff 与冻结哈希校验]
  I -->|代码修改: Engineer| V
  V --> E[GPU 调度器 + 证据控制器]
  E -->|L2 低保真筛选 / L4 配对序贯检验| EV[确定性评估器]
  EV -->|异常 / 证据冲突 / 晋升 / 高风险| R[独立 Reviewer]
  EV -->|结果明确且开启 auto_decide_clear| AP[策略闸门 & SQLite WAL]
  R --> D[Coordinator: 最终裁决]
  D --> AP
  AP -->|ACCEPT / REJECT / BRANCH / STOP| H

  P3[Phase 3: 硬件世界模型] -. 先验与 OOD 检测 .-> E
  P4[Phase 4: 因果假设图] -. 去重与机制关联 .-> H
  P5[Phase 5: 科研记忆] -. 作用域经验检索 .-> H
  P6[Phase 6: 受控 RSI 元循环] -. 策略参数晋升 .-> E
```

---

## Trace Viewer 可视化界面（`Phase N1`）

ResearchLoop 内置零外部依赖、严格只读的 Web 可视化工具（[`tools/traceview/`](tools/traceview/)），以 `mode=ro` + `PRAGMA query_only=ON` 读取任意实验 `state.db`，并支持一键导出离线单文件 HTML 报告。

### 运行总览、目标迭代曲线与多 Harness 权限画像
![Trace Viewer 总览界面](docs/assets/traceview-overview.png)
*开放改码 GPU 实验（`attn-adaptive-4`），混合调度 3 个独立 ACP Harness：`Antigravity`（Coordinator）、`Claude Agent`（Engineer）与 `Codex`（Reviewer）。*

### 跨 Harness 地铁图流向、人工审批闸门与压缩时间线
![Trace Viewer 跨 Harness 流向与时间线](docs/assets/traceview-flow.png)

### Phase 9（`researchloop_v2`）：Memory 召回、RSI 调优标记与 `param_file` 快速通道
![Trace Viewer Phase 9 流向图](docs/assets/traceview-phase9.png)

> **为什么 Phase 9 截图里只看到 1 条 `orca` 泳道（且没有 `engineer`）？**  
> 多 Harness 按角色混配能力完全保留（见前两张图）。Phase 8 与 Phase 9 基准刻意将所有启用角色钉死在同一条 `orca (Codex)` 底座上，只为在与单兵 `Orca`、`autoresearch` 正面对比时**控制模型变量，测框架差异而非模型差异**。同时由于开启了 `benchmark.param_file`，纯 `tunable_params` JSON 改参走确定性快速通道提交（`0` 次 Engineer 调用）；只要任务涉及代码修改，就会自动调度 `roles.engineer`。

```bash
# 纯 Python 标准库（无需 uv 或运行时依赖）；自动发现 ~/.local/state/researchloop，也可用 --db PATH 指定
python3 tools/traceview/traceview.py runs
python3 tools/traceview/traceview.py serve --port 8765
python3 tools/traceview/traceview.py export --db ~/.local/state/researchloop/<project> --run <RUN_ID> -o trace.html
```

---

## 项目迭代路径（Phase 1 → Phase 12）

每个阶段均通过可选配置接入（不破坏前一阶段行为），配套独立 ADR 架构决策记录，并**完整公开负结果与边界条件**。

| 阶段 | 核心主题 | 关键能力 | 实测结论与诚实反思 | 文档 |
|---|---|---|---|---|
| **Phase 1** (M0–M3) | **可信运行时** | SQLite WAL 断点恢复、脱离式 GPU 监控器（NVML UUID 整卡锁与进程组清理）、受保护路径校验、ACP v1 与 Stably Orca 适配器 | 完成真机 GPU 执行与跨 Harness 联调（`Antigravity → OpenCode/Codex/Claude`、`Orca → Codex`） | [ADR-0001](docs/ADR-0001-architecture.md) |
| **Phase 2** | **自适应证据循环** | `adaptive_v1`：多保真度阶梯、ABBA 配对序贯检验、信息增益/成本评分、Reviewer 路由、防震荡 | 显著降低回退与指标缺陷，减少 4–9× Review；**边界：** 简单任务下每个候选多花 ~2.4× GPU 开销 | [ADR-0002](docs/ADR-0002-evidence-loop.md) · [结果](docs/phase2/RESULTS.md) |
| **Phase 3** | **硬件世界模型** | 实测设备曲线、结构化 Host 发射开销模型（`hwm-3.1`）、残差置信区间、OOD 外推告警 | 测试集 MAPE 7.1%（静态 Roofline 为 22.8%）；检出 12/12 构造外推样例 | [ADR-0003](docs/ADR-0003-hardware-world-model.md) · [结果](docs/phase3/RESULTS.md) |
| **Phase 4** | **因果假设图** | 结构化声明（`proposed` → `supported`/`refuted`）、2×2 析因实验、主动鉴别实验 | 紧预算下显著优于 MCTS（+7.65 分）；**边界：** 2× 预算时 MCTS 反超（−1.6 分） | [ADR-0004](docs/ADR-0004-causal-hypothesis-graph.md) · [结果](docs/phase4/RESULTS.md) |
| **Phase 5** | **可证伪科研记忆** | 带作用域与反例的经验库、迁移适用性评估、声明式 Transfer Probe | 较无记忆提升 +7.76 分，在 5/6 反例目标上正确预警；同卡 Probe 通常不划算 | [ADR-0005](docs/ADR-0005-research-memory.md) · [结果](docs/phase5/RESULTS.md) |
| **Phase 6** | **受控递归自改进** | `researchloop rsi`：在可信内核保护下自动优化 Phase 2 策略参数，经独立门控与金丝雀验证 | 实测真实增益 +0.97 分（未见任务族 +1.52），零误晋升；**边界：** 1–4 代即饱和，回本需 ~1.2×10⁵ 次任务 | [ADR-0006](docs/ADR-0006-recursive-self-improvement.md) · [结果](docs/phase6/RESULTS.md) |
| **Phase 7** | **基准协议 (`rlbench-1`)** | 冻结任务契约 `rlbench-contract-1`、缺失值不归零账本、KM/RMST 删失统计、6 个真实 GPU + 5 个模拟任务 | 47 项预注册检验通过 43 项；暴露低保真度陷阱与预算反转现象 | [ADR-0007](docs/ADR-0007-researchloopbench.md) · [结果](docs/phase7/RESULTS.md) |
| **Phase 8** | **整系统对比 (`rlbench-1`)** | 同用 Orca + Codex 在 RTX 3070 Ti（`n=5–6`）正面对比 **Orca 单兵** 与 **autoresearch** | **未超越参考：** `autoresearch` 在 AUC 上显著领先（+14.0, Holm `p=0.006`），token 仅 1/3–1/4、耗时 1/5–1/8；但独立 Reviewer 抓出了参考与 Oracle 均漏检的 `system-offload` 跨调用 CUDA 竞态（192–199/200 次出错） | [ADR-0008](docs/ADR-0008-whole-system-benchmark.md) · [结果](docs/phase8/RESULTS.md) |
| **Phase 9** | **`researchloop_v2` + `rlbench-2`** | 自适应联合优先策略、`param_file` 快速通道（0 次 Engineer）、`review_in_repo`、`auto_decide_clear`。4 个高混淆 GPU 任务的历史实测均未启用强效应快速通过 | RTX 3070 Ti 实测（`n=4`，三组统一用 `Orca + Codex` 控制变量；因 Codex 周额度仅余 `9%`，未继续跑 RTX A2000 组）：全面优于单兵 `orca`（Utility **+10.55**、AUC **+33.37**、GPU-s **−64.3 s**）；GPU-s 追平 `autoresearch`（`60.7` vs `60.1`），AUC 差距缩半（`−6.73`, Holm `p=0.425` 不再显著），且保持 **0.00** 假阳性（vs `0.75/run`）。**遗留差距：** 多冷会话耗费仍高、Reviewer `concerns` 会在 `stochastic-gpu-train` 提前触发人工中断 | [实测报告](docs/phase9/RESULTS.md) · [rlbench-2](benchmarks/rlbench2/README.md) |
| **Phase 10**（示范） | 证据与预算 | 有界早停、首轮完整测量、统计异议补测、ACP 协调会话续接 | 两个任务各跑一次对照，最终得分持平，合计耗时减少 37%，GPU 时间减少 18%。单独开启早停前探索提示后，训练得分从 77.74 提高到 83.87，多用 85 秒。各项优化按需开启。| [配置与设计](docs/ADR-0009-evidence-efficiency.md) · [实测](docs/phase10/RESULTS.md) |
| **Phase 11**（示范） | 开放式语言模型训练 | 智能体直接修改训练代码，独立复审。用 `journal` 跟踪决策，用 `paper` 根据实验快照撰写英文初稿。 | 接受首次联合修改，第二次修改未达到采纳标准。两轮决策均无需人工裁定。 | [指南](docs/phase11/README.md) · [结果](docs/phase11/RESULTS.md) · [写作样稿](docs/phase11/paper/manuscript.md) |
| **Phase 12**（示范） | 植物物候 | Codex 提出假设，Claude 实现，Antigravity 复审。用 CUDA 拟合模型，锁定后再评估。 | 在同时留出区域和年份的 42 个站点年中，平均绝对误差从 11.31 天降至 6.46 天。该示例移除冷量后，仅一条预测发生变化。 | [方案](docs/phase12/README.md) · [结果](docs/phase12/RESULTS.md) · [写作样稿](docs/phase12/paper/manuscript.md) |
| **Phase N1** *(非系统)* | **Trace Viewer UI** | 纯标准库只读 Web 界面 + 离线 HTML 导出 + 地铁图 Harness 流向图 | 13 项隔离与接口测试通过；已在真实多 Harness 与 Phase 9 DB 验证 | [N1 说明](docs/roadmap/N1_trace_viewer.md) |

---

## 适用边界、设计权衡与工程细节

### 1. 何时用 ResearchLoop，何时直接用单 Agent 贪心（`autoresearch` / `Orca`）？

| 场景特征 | 推荐方案 | 实证依据 |
|---|---|---|
| **小旋钮空间（≤ 15 个配置）、高信噪比、低风险** | 单强模型（`autoresearch`） | 单次热会话（Prompt Cache ~95%）、耗时 ~80–160 s，能以 1/3–1/4 token 达到同样最优解（Phase 8）。 |
| **高噪声测量（CV ≥ 2%）、存在大量微弱干扰项** | **ResearchLoop（`researchloop_v2`）** | `noisy-dynamic-mlp` 上配对序贯检验保持 **0.00** 假阳性，而 `autoresearch` 产生了 **3 次误接收**（Phase 9）。 |
| **开放式代码修改、存在 CUDA 异步/竞态/刷指标风险** | **ResearchLoop（`researchloop_v2`）** | `protected_paths`、`frozen_files` 与跨模型 `Reviewer` 能拦下快速评估器漏检的并发缺陷（Phase 8 `system-offload`）。 |
| **高噪声 ML 训练的无人值守长跑** | `researchloop_v2` *(注意下方边界)* | 当前 `validate_decision()` 会把 `ACCEPT + concerns` 拦截为 `NEEDS_HUMAN`。Phase 10 可为明确标注的纯统计异议开启限次补测和独立复审。 |

### 2. 安全、权限与隔离边界

- **Git worktree 仅做版本隔离，不是 OS 级沙箱。** `PermissionPolicy` 仅约束通过 ACP `session/request_permission` 与 `fs/*` 发起的调用；Agent 自带且绕过 ACP 的内部工具不受运行时拦截。
- **Orca 审批边界：** Orca Worker 遵循底层 CLI 自身的权限设置，不走 ResearchLoop 的 ACP 策略中介；但任务结束后的**主仓库零污染检查**（`repo_modified_by_agent`）、`protected_paths` diff 拦截与 `frozen_files` SHA-256 校验依然强制生效。
- **进程清理边界：** 实验进程运行在 `supervisor.py` 拉起的独立会话与进程组内；超时或取消会向进程组及观测到的所有后代进程发送 `SIGTERM` → `SIGKILL`。若子进程脱离父树并自行调用 `setsid()` 仍可能逃逸，完整隔离需引入 cgroups（`systemd-run --user --scope`）。
- **快速通道边界：** `benchmark.param_file` 仅在非 `revise` 模式、目标为安全相对路径且不命中 `protected_paths` 时生效；涉及源码改动时自动回退到完整的 `Engineer` Agent 流程。
- **Trace Viewer 隔离边界：** `tools/traceview/` 不导入 `researchloop` 任何模块、纯 Python 标准库实现、以 `mode=ro` + `PRAGMA query_only=ON` 打开数据库、文件读取严格限定在 state 目录内、Agent 文本全量 HTML 转义、默认仅绑定 `127.0.0.1`（无鉴权，请勿公网暴露）。

### 3. 统计、计费与会话开销细节

- **缺失值绝不归零（`Ledger`）：** 仅在 Harness 实际返回 token/USD 时才计入账本与预算检查；未上报字段严格保留为 `missing`（`None`）。
- **配对数下限。** 强效应快速接受要求至少两组自身配对。常规检验仍可能凭池化方差接受单组结果。可设 `evidence.stats.min_own_pairs_accept: 2`，让两条路径都要求至少两组。
- **会话开销。** Phase 9 的 Orca + Codex 每次运行平均用时 574 秒。Phase 10 可通过 `agents.reuse_coordinator_session` 尝试续接 ACP 协调会话。Orca 仍按原方式调度。
- **单机调度边界：** 通过 NVML UUID 在 SQLite `BEGIN IMMEDIATE` 事务中原子预留整张 GPU；暂不支持跨机集群、任务抢占或 MIG 时分。

### 4. 环境与复现细节

- **外部 GPU Python 隔离：** 基准任务通过 `RL_BENCH_PYTHON` 指定带 PyTorch+CUDA 的解释器（默认指向本机 `comfyi` 环境，跨机器运行需显式设置该环境变量）。
- **Phase 8 冻结校验：** [docs/phase8/prereg-hashes.txt](docs/phase8/prereg-hashes.txt) 锁定了 38 个仓库内文件（`rlbench-1`、`src/researchloop/bench/`、`adapters/orca.py`、Phase 8 脚本与文档）及 2 个本地 `~/rlbench8/` 产物（共 40 条校验记录）的 SHA-256，并在 CI 中自动核验仓库文件。

---

## 快速开始

### 安装

```bash
git clone https://github.com/YichengDuan/research-A-loop.git
cd research-A-loop
uv sync                      # Python >= 3.11; 依赖: pydantic, typer, pyyaml, psutil, nvidia-ml-py
uv run researchloop --help
```

### 零 LLM / 零 GPU 快速体验

```bash
examples/setup_example.sh toy-cpu /tmp/toy-cpu
uv run researchloop doctor -c /tmp/toy-cpu/researchloop.yaml
uv run researchloop run    -c /tmp/toy-cpu/researchloop.yaml
uv run researchloop report -c /tmp/toy-cpu/researchloop.yaml
```

### 用 CPU 试跑 Phase 10（消耗 ACP 额度）

安装并登录 Codex ACP 后，可以用[完整示例](examples/toy-cpu/researchloop-acp.yaml)试跑。默认的 Mock 示例仍可离线使用。

```bash
demo=$(mktemp -d)
examples/setup_example.sh toy-cpu "$demo/repo"
uv run researchloop run -c "$demo/repo/researchloop-acp.yaml"
uv run researchloop report -c "$demo/repo/researchloop-acp.yaml"
```

### `researchloop_v2` 推荐配置片段

```yaml
# 可选增量片段：合入完整 researchloop.yaml（完整配置还需提供 harnesses、roles、metrics）。
# 所有 v2 字段默认均为 false / null，未显式开启时完全保持 Phase 1–8 原行为。
project:
  name: my-gpu-opt
  review_in_repo: true             # 只读 Reviewer 复用主仓库 cwd，免去 worktree 发现等待

research:
  goal: Minimize seconds_per_step subject to accuracy constraints
  auto_decide_clear: true          # 结果明确且无审稿异议时自动裁决

benchmark:
  command: ["{python}", "{repo}/bench/bench.py"]
  param_file: rl_candidate.json    # 纯参数假设走确定性快速提交通道

evidence:
  policy: adaptive_v1
  stats:
    pairing: promotion
    alpha: 0.075
    min_df_accept: 2
    strong_effect_min_df: 1        # 可选的强效应快速通过，Phase 9 历史实测未开启
    strong_effect_sigma: 8.0
```

---

## 接入真实 Agent（ACP 与 Orca）

`roles:` 下的 `coordinator`、`engineer`、`reviewer` 可独立绑定到 `harnesses:` 中的任意具名执行器，自由混配 ACP 与 Orca（也可以像 Phase 8/9 基准那样全部固定为同一个 `orca-codex` 以控制变量）。

```yaml
harnesses:
  antigravity:
    type: acp
    options: {command: [agy, acp], session_config: {mode: default}}
  claude:
    type: acp
    options: {command: [claude-agent-acp], session_config: {mode: default}}
  opencode:
    type: acp
    options:
      command: [/opt/OpenCode/resources/opencode-cli, acp]
      inject_files: {opencode.json: {permission: {bash: ask, edit: ask, webfetch: ask}}}
  codex:
    type: acp
    options: {command: [codex-acp], session_config: {mode: read-only}, harness_sandbox: read-only}
  deepseek:    {type: acp, options: {command: [dsh, --profile, acp]}}
  orca-codex:  {type: orca, options: {agent: codex}}

roles:
  coordinator: {harness: antigravity}
  engineer:    {harness: claude}
  reviewer:    {harness: codex}   # 可选：通过 evidence.routing.reviewer_pool 开启多 Reviewer 汤普森采样路由
```

详细兼容性与权限中介验证矩阵见 [docs/compatibility.md](docs/compatibility.md)。

---

## 基准测试套件（`rlbench-1` 与 `rlbench-2`）

- **`benchmarks/rlbench1/`**（Phase 7–8，已冻结）：6 个真实 GPU 任务 + 5 个模拟任务（小旋钮空间、大信噪比）。
- **`benchmarks/rlbench2/`**（Phase 9）：4 个高混淆真实 GPU 任务（24–36 个配置）：`noisy-dynamic-mlp`（36）、`epistatic-tiled-attn`（32）、`stochastic-gpu-train`（36）、`system-offload-v2`（24）。

`--check`、`smoke` 与 `oracle` 均消耗 **0 LLM token**；真实 Agent `run` 对比实验需要启动 `orca-ide serve`，且各对比组统一使用同一个 `Codex` 底座（详见 [docs/phase9/RESULTS.md](docs/phase9/RESULTS.md)）。

```bash
export RL_BENCH_PYTHON=/path/to/torch-cuda/bin/python
uv run python scripts/phase9_contracts.py --check
uv run python scripts/phase9_system.py smoke --device rtx3070ti
uv run python scripts/phase9_system.py oracle --suite rlbench2 --device rtx3070ti --rounds 3 --levels 4
```

---

## CLI 命令速查

| 命令 | 用途 |
|---|---|
| `researchloop init` / `doctor` | 生成配置；检查 Git、SQLite、NVML/GPU、Orca 与 ACP 握手（零 token） |
| `researchloop run` / `status` / `report` | 启动或续跑循环、查看预算与迭代状态、导出 Markdown 实验报告 |
| `researchloop journal -c CONFIG --watch -o JOURNAL.md` | 持续更新 Markdown 日志，记录测量、复审、暂停和人工裁定 |
| `researchloop paper -c CONFIG --prepare-only -o preview` | 将证据快照导出到新目录，不调用模型。去掉 `--prepare-only` 会向 Antigravity 发送所选记录并消耗额度。可用 `--study` 和 `--skill` 补充研究背景与写作指南。初稿需核对，不影响实验决策。 |
| `researchloop pause` / `resume` / `stop` | 生命周期控制及人工审批恢复（`NEEDS_HUMAN`） |
| `researchloop experiment` / `scheduler` | 独立 GPU 实验队列与崩溃恢复 |
| `researchloop evidence traces/replay/simulate` | 查看决策轨迹、离线策略回放与合成世界仿真 |
| `researchloop hw discover/calibrate/collect/fit/predict/diagnose` | Phase 3 硬件画像标定、残差拟合与瓶颈诊断 |
| `researchloop graph` / `memory` / `rsi` / `bench` | Phase 4–7 因果假设图、科研记忆、受控 RSI 与基准协议 |
| `python3 tools/traceview/traceview.py serve/export` | Phase N1 只读 Web Trace 可视化与独立 HTML 导出 |

---

## 测试方法

```bash
uv run pytest -q -m "not gpu and not harness"                      # 离线测试，无需 ACP 或 GPU
uv run pytest -q                                                   # 若检测到空闲 NVIDIA GPU 与 PyTorch 环境会额外运行 1 条真机 GPU 端到端测试，否则自动跳过
uv run pytest tools/traceview -q                                   # 13 passed（Trace Viewer 隔离与接口测试）
RL_BENCH_PYTHON=/path/to/torch-cuda/bin/python uv run pytest -m gpu # 真实 GPU 调度与执行测试
RL_REAL_HARNESS=1 uv run pytest -m harness -s                      # 真实 ACP Harness 联调（消耗 token）
RL_REAL_ORCA=1 uv run pytest -m harness -s tests/test_real_orca.py # 真实 Orca Worker 联调（消耗 token）
```

---

## 仓库结构

```text
├── .github/workflows/      # 离线测试、契约与哈希核验、按版本标签发布
├── benchmarks/
│   ├── rlbench1/           # Phase 7-8 基准任务契约、Kernel 与评估器（已冻结）
│   └── rlbench2/           # Phase 9 高混淆真实 GPU 基准测试套件
├── docs/                   # ADR 架构决策 (0001-0009)、兼容性矩阵、截图资源、Phase 2–12 报告
├── examples/               # 可直接运行的 toy-cpu、torch-gpu、attn-gpu、bottleneck-gpu、hw-probe、mini-gpt 和 phenology 示例
├── scripts/                # Phase 2–12 实验驱动、契约生成与统计分析脚本
├── src/researchloop/       # 核心运行时、适配器 (ACP/Orca/Mock)、evidence、hwmodel、hypgraph、memory、rsi、bench
├── tests/                  # 运行时、调度器、端到端、基准契约与 v2 改进测试
└── tools/traceview/        # Phase N1 独立只读 Trace Viewer UI 与测试
```

---

## 引用方式

仓库根目录包含 [`CITATION.cff`](CITATION.cff)，GitHub 页面右侧栏会自动生成 **"Cite this repository"** 一键 **APA / BibTeX** 引用按钮。如果您在学术研究或工程实践中使用了 ResearchLoop、`rlbench-1` / `rlbench-2` 基准套件或 Trace Viewer，欢迎使用以下格式引用：

```bibtex
@software{duan2026researchloop,
  author       = {Duan, Yicheng},
  title        = {{ResearchLoop}: A Lightweight, Recoverable, Harness-Agnostic Runtime for Autonomous Research Experiment Loops},
  year         = {2026},
  version      = {0.2.0},
  license      = {MIT},
  url          = {https://github.com/YichengDuan/research-A-loop}
}
```

> 纯文本格式：Duan, Y. (2026). *ResearchLoop: A Lightweight, Recoverable, Harness-Agnostic Runtime for Autonomous Research Experiment Loops* (Version 0.2.0) [Software]. `https://github.com/YichengDuan/research-A-loop`

---

## 致谢与参考来源

ResearchLoop 是一个独立的开源项目，依托开放协议与基础软件生态构建，并在设计思路或基准对比上受益于以下先驱工作、系统与论文。各阶段的完整文献阅读笔记与新颖性对照见 [`docs/roadmap/08_references.md`](docs/roadmap/08_references.md)。

- **自主科研循环与可信实验 Kernel（Phase 1–2、8–9）：**
  - [autoresearch](https://github.com/karpathy/autoresearch)（Andrej Karpathy）—— 极简 `program.md` Keep-or-Revert 循环与固定实验预算设计，并在 Phase 8–9 中按协议级忠实复现作为核心对比基线。
  - [pi-autoresearch](https://github.com/davebcn87/pi-autoresearch) —— 轻量实验循环机制、反压（backpressure）、防震荡控制与校验门控保留规则，启发了 Phase 2 的证据控制与 Phase 8 对照设计。
  - [Outerloop](https://github.com/outerloop-science/outerloop) —— 可信科研 Kernel 隔离、独立评测边界与预算治理理念，直接促成了本项目“LLM 提案权与 Runtime 裁决权分离”的架构。
  - *Recovering Wasted Compute in Autoresearch Agents*（[arXiv:2608.10424](https://arxiv.org/abs/2608.10424)，[代码](https://github.com/tingtang2/autoresearch-compute-recovery)）—— 关于重复失败与搜索预算浪费的实证分析，为 Phase 2、4、5 提供了重要参考。
- **Agent 互操作协议与执行底座（Phase 1、8–9）：**
  - [Agent Client Protocol (ACP)](https://agentclientprotocol.com)（[GitHub](https://github.com/agentclientprotocol)）—— 开放的 JSON-RPC stdio 协议，使 ResearchLoop 的通用 `AcpAdapter` 与按角色权限中介能够无缝驱动 Antigravity（`agy acp`）、Claude Code（`@agentclientprotocol/claude-agent-acp`）、Codex（`@agentclientprotocol/codex-acp`）、OpenCode（`opencode-cli acp`）与 DeepSeek Harness（`dsh --profile acp`）。
  - [Stably Orca](https://github.com/stablyai/orca) —— 无头 Worker 监督与 worktree 编排能力，通过 `OrcaAdapter` 接入系统并在 Phase 8–9 中作为单兵参考基线参与实测。
- **硬件反馈优化、假设搜索与受控递归自改进（Phase 3–6）：**
  - [KernelAgent](https://github.com/meta-pytorch/KernelAgent) 与 [AutoKernel](https://github.com/RightNow-AI/autokernel)（[arXiv:2603.21331](https://arxiv.org/abs/2603.21331)）—— 面向硬件性能反馈的 GPU Kernel 优化与 Profiling 瓶颈诊断（Phase 3）。
  - [Arbor](https://arxiv.org/abs/2606.11926)、[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)（[arXiv:2509.19349](https://arxiv.org/abs/2509.19349)）与 [AlphaEvolve](https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/architecture-and-workflows) —— 假设树精化、父代采样及多阶段候选评估机制（Phase 2、4、6）。
  - *Recursive Self-Improvement of AI Research Agents*（[AIDE²](https://arxiv.org/abs/2609.26457)）、[Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) 及 Anthropic 的 [*When AI Builds Itself*](https://www.anthropic.com/institute/recursive-self-improvement) —— 留出集晋升验证与防止自指过拟合的安全边界（Phase 6；详见 [ADR-0006](docs/ADR-0006-recursive-self-improvement.md)）。
- **核心开源基础设施：**
  - 基于 [uv](https://github.com/astral-sh/uv)、[Pydantic](https://github.com/pydantic/pydantic)、[Typer](https://github.com/fastapi/typer)、[PyYAML](https://github.com/yaml/pyyaml)、[psutil](https://github.com/giampaolo/psutil)、[SQLite](https://www.sqlite.org/)、[PyTorch](https://pytorch.org/) 及 [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/)（`nvidia-ml-py`）构建。

> **独立性声明：** 上述外部项目、协议与学术论文仅作为本项目的技术参考、互操作对接对象或实验对比基线而致谢与引用。ResearchLoop 为独立开发项目，与上述作者或机构不存在隶属或背书关系。

---

## 许可证

本项目基于 [MIT License](LICENSE) 开源。贡献指南见 [CONTRIBUTING.md](CONTRIBUTING.md)。
