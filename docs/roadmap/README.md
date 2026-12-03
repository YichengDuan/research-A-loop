# ResearchLoop · 研发与创新路线图

初版 roadmap-v0.1 · 2026-11-26

本目录保留各阶段最初的设计和当时的进度。整系统实验进展见 [Phase 8](../phase8/RESULTS.md)、[Phase 9](../phase9/RESULTS.md) 和 [Phase 10 试验](../phase10/RESULTS.md)。新配置的适用条件与回退方式见 [ADR-0009](../ADR-0009-evidence-efficiency.md)。

## 总体定位

Resource-Aware Self-Evolving Research Runtime：跨 Harness、资源感知、证据驱动、自我改进的科研运行时。Orca 管理 Agent 协作；ResearchLoop 管理研究策略、实验、验证与预算；后续独立 Memory 层负责经验积累。

核心假设：在固定底层模型、硬件及 GPU/Token/墙钟预算下，改善科研决策比增加 Agent 数量更有效。目标不是宣称全面击败所有系统，而是先在 GPU/AI 系统优化任务上建立可重复验证的优势。

## 文件索引

| 文件 | 内容 | 状态 |
|---|---|---|
| [01_phase1_runtime.md](01_phase1_runtime.md) | 已冻结的 Runtime 与 Orca 集成规范摘要 | 正在实施，不修改 |
| [02_phase2_evidence_loop.md](02_phase2_evidence_loop.md) | 自适应证据获取、保真度、协作路由 | 已实现 M2.0–M2.5（[ADR-0002](../ADR-0002-evidence-loop.md)、[结果](../phase2/RESULTS.md)，含负结果）；真实 held-out 任务（真实 Agent）预注册判定：证明特定边界（RESULTS §7） |
| [03_phase3_hardware_world_model.md](03_phase3_hardware_world_model.md) | 跨层性能模型、反事实推理、主动诊断 | 已实现 M3.0–M3.5，两轮预注册验证（第二轮 hwm-3.1：结构化 host 开销模型，修复残差问题；H3 视频任务未运行；[ADR-0003](../ADR-0003-hardware-world-model.md)、[结果](../phase3/RESULTS.md)，含负结果） |
| [04_phase4_causal_hypothesis_graph.md](04_phase4_causal_hypothesis_graph.md) | 因果假设图、干预实验、组合优化 | 已实现 M4.0–M4.3，M4.4 部分（双 GPU 真实验证，A2000 在负载干扰下运行；未运行 H3 与 LLM 实验；[ADR-0004](../ADR-0004-causal-hypothesis-graph.md)、[结果](../phase4/RESULTS.md)，含失败预测） |
| [05_phase5_research_memory.md](05_phase5_research_memory.md) | 可执行、可证伪、可迁移科研经验 | 已实现 M5.0–M5.2，M5.3 部分（模拟 + 真实记录回放 + 双 GPU 真实 transfer probe；未运行 LLM Agent 对照与 dense RAG；M5.4 决定暂不引入 graph/embedding/latent；[ADR-0005](../ADR-0005-research-memory.md)、[结果](../phase5/RESULTS.md)，含失败假设） |
| [06_phase6_recursive_self_improvement.md](06_phase6_recursive_self_improvement.md) | 多时间尺度 RSI、独立验证、策略晋升 | 已实现 M6.0–M6.4，M6.5 部分（Trusted Kernel + 多世代 meta loop，模拟中预注册验证；真实记录回放 + 真实 GPU 试运行 + 免费 LLM proposer；可变面仅限 Phase 2 证据策略参数；[ADR-0006](../ADR-0006-recursive-self-improvement.md)、[结果](../phase6/RESULTS.md)，含失败假设） |
| [07_researchloopbench.md](07_researchloopbench.md) | 统一 Benchmark、对照与消融协议 | 已实现 rlbench-1（任务契约、资源账本、固定预算与删失 time-to-target、配对统计；6 个真实小 GPU 任务在两张 GPU 上以 oracle 评分，5 个模拟任务复现 P2/P4/P5/P6；未运行 H3、多卡与真实 LLM Agent；[ADR-0007](../ADR-0007-researchloopbench.md)、[结果](../phase7/RESULTS.md)，含失败预测与预算依赖的结论反转） |
| [08_references.md](08_references.md) ([EN](08_references_en.md)) | 参考项目、论文及差异化阅读路线 | Phase 8 整系统基准（从 Orca 启动、真实 Codex Agent、rlbench-1 真实任务）：在协议层复现 Orca 单独运行与 autoresearch / pi-autoresearch 决策规则；其余参考未运行（需 API key、闭源或目标不同）。预注册判定：ResearchLoop **未**超越参考系统（autoresearch 的 AUC 显著更优，与 Orca 单独运行无显著差异）。Reviewer 发现 rlbench-1 offload 内核的跨调用竞争（预取配置连续调用时输出错误），两个参考系统均提交了该错误配置。因配额只运行一半设计（n = 5–6，仅 RTX 3070 Ti），运营者决定不再运行 A2000 半部。[ADR-0008](../ADR-0008-whole-system-benchmark.md)、[结果](../phase8/RESULTS.md) |
| [N1_trace_viewer.md](N1_trace_viewer.md) | 非系统阶段：单次研究循环的只读 Trace 可视化（各 Harness 行为、ACP 记录、实验与决策） | 已实现并测试；不改动 Runtime，可随时删除 |

## 不变的原则

- 保持少 Agent：最多三个逻辑角色（Coordinator、Engineer、按需 Reviewer），默认最多两个同时活跃的 LLM Agent；GPU Runner 不使用 LLM。后续阶段先优化策略而不是扩张团队。
- Role、Harness、模型配置解耦；可选 Orca/独立 CLI 适配，禁止假设不同 Harness 功能等价。默认不自动启用付费模型。
- 可信 Runtime 管理实验状态、预算、资源锁、评价及停止条件；Agent 不得通过修改评分器或测试数据获得虚假收益。
- 先本地单机，后续再扩展；默认整卡独占、严格 Benchmark，硬件探测而非硬编码。
- 所有新增策略以可替换、可禁用的方式接入 Phase 1 已有接口；不为后续研究提前改动正在开发的核心。
- 先做离线或模拟验证，再做小规模 GPU 实验，最终才扩大至完整 H3 视频生成。

## 研究依赖关系

```mermaid
flowchart TD
  P1[Phase 1: Reliable Runtime] --> P2[Phase 2: Evidence Loop]
  P2 --> P3[Phase 3: Hardware World Model]
  P2 --> P4[Phase 4: Causal Hypothesis Graph]
  P3 --> P4
  P4 --> P5[Phase 5: Research Memory]
  P2 --> P6[Phase 6: RSI]
  P5 --> P6
  B[ResearchLoopBench] -.-> P2
  B -.-> P3
  B -.-> P4
  B -.-> P5
  B -.-> P6
```

## 开工与晋升规则

Phase 1 完成后，先记录实际接口、测试通过情况、已知问题及基线版本，才能开始 Phase 2。每阶段应有独立分支、ADR、预注册假设、实现、消融、复现脚本、失败记录、研究报告与回滚路径。不要把所有阶段一次性发给编码 Agent 执行；每次只指定一个阶段和一个明确的里程碑。

本文档中的性能数字是挑战目标或实验设计参数，**并非实测结果**。创新点属于待验证研究假设，不宣称首创；相关工作和链接来自此前调研，开始各阶段前应重新核对论文及源码版本。
