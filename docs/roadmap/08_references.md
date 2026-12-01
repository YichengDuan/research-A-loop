# References — 相关工作与源码阅读路线

[English](08_references_en.md) | [简体中文](08_references.md)

以下链接和项目来自此前讨论与公开资料调研，**本次打包没有重新联网验证全部链接、最新版本、论文数据或许可证**。开工各阶段时应核对原始论文、官方仓库、版本/commit、许可证及真实复现条件。仅将相关工作作为技术参考，不以未经复现的公开结果证明本项目领先。

| 参考 | 链接 | 阅读重点 | 对应阶段 |
|---|---|---|---|
| Agent Client Protocol (ACP) | https://agentclientprotocol.com | JSON-RPC stdio 协议、会话模式、工具权限中介 | 1 |
| Orca | https://github.com/stablyai/orca | Harness 集成、Worker、Worktree、Orchestration | 1, 8–9 |
| Orca orchestration | https://orca.dev/docs/cli/orchestration | CLI capability、任务生命周期 | 1 |
| Outerloop | https://github.com/outerloop-science/outerloop | 可信科研 Kernel、独立评价、预算、syscall | 1–2 |
| Outerloop site | https://outerloop.science/ | 系统架构与研究定位 | 1–2 |
| pi-autoresearch | https://github.com/davebcn87/pi-autoresearch | hooks、backpressure、anti-thrash、上下文轮换 | 2, 8 |
| autoresearch | https://github.com/karpathy/autoresearch | 简洁 Keep-or-Revert 与固定实验预算 | 2, 8–9 |
| KernelAgent | https://github.com/meta-pytorch/KernelAgent | 硬件反馈、多 Agent 优化与正确性 | 3 |
| KernelAgent blog | https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/ | 硬件性能反馈设计 | 3 |
| AutoKernel | https://github.com/RightNow-AI/autokernel | 模型级 profiling 与算子优化 | 3 |
| AutoKernel paper | https://arxiv.org/abs/2603.21331 | 系统设计及评估 | 3 |
| Arbor | https://arxiv.org/abs/2606.11926 | Hypothesis Tree Refinement、Coordinator/Executor | 4 |
| ShinkaEvolve | https://github.com/SakanaAI/ShinkaEvolve | Parent sampling、novelty、模型选择 | 2, 4, 6 |
| ShinkaEvolve paper | https://arxiv.org/abs/2509.19349 | 程序进化、样本效率 | 4 |
| AlphaEvolve | https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/architecture-and-workflows | 候选数据库、多阶段评价、异步搜索 | 4 |
| Recovering Wasted Compute in Autoresearch Agents | https://arxiv.org/abs/2608.10424 | 重复失败、搜索预算、低效分析 | 2, 4, 5 |
| Compute recovery code | https://github.com/tingtang2/autoresearch-compute-recovery | 可复现机制与消融 | 2, 4 |
| Recursive Self-Improvement of AI Research Agents (AIDE²) | https://arxiv.org/abs/2609.26457 | 自我改进、独立任务评估 | 6 |
| Darwin Gödel Machine | https://arxiv.org/abs/2505.22954 | 自修改 Agent 归档与实证验证 | 6 |
| When AI Builds Itself (Anthropic) | https://www.anthropic.com/institute/recursive-self-improvement | 递归自改进的安全边界与风险分析 | 6 |
| NVIDIA NVML | https://docs.nvidia.com/deploy/nvml-api/ | GPU 探测与监控 | 1, 3 |
| Nsight Systems | https://docs.nvidia.com/nsight-systems/ | Timeline、计算通信重叠 | 3 |
| Nsight Compute | https://docs.nvidia.com/nsight-compute/ | Kernel metrics、计数器 | 3 |

## 进一步检索主题（未形成完整文献综述）

P2：multi-fidelity Bayesian optimization、value of information、sequential experimental design、best-arm identification、cost-aware model routing、confidence calibration；核查 KernelBrain、AutoProfiler 等近期工作。

P3：Roofline、resource-constrained DAG scheduling、GPU performance modeling、learned cost model、cross-device calibration、active profiling、KernelPro。

P4：causal discovery、interventional experiment design、factorial design、interaction-aware combinatorial search、hypothesis tree refinement、MCTS、evolutionary search。

P5：agent memory、case-based reasoning、provenance、scientific knowledge graphs、continual learning、cross-model latent/KV-cache transfer、applicability-aware retrieval。

P6：automated algorithm design、meta-learning、self-improving agents、held-out evaluation、adaptive overfitting、reward hacking、safe policy promotion。

## 源码阅读顺序

Outerloop → pi-autoresearch → KernelAgent → AutoKernel → Arbor → ShinkaEvolve → AIDE²。按机制阅读而非复制整个项目。每次记录具体文件、commit、输入输出、算法、资源复杂度、许可证、可复现性和差异化机会。

## 创新性检查

每个研究假设在立项前独立完成 prior-art matrix：已有方法、相同点、真正新增机制、可检验预测、必要对照、局限。若已有方法完全覆盖某一创新主张，应修改后续研究问题，而不修改正在实施的 Phase 1。
