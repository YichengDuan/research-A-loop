# Phase 4 — Causal Hypothesis Graph

状态：研究设计。依赖 Phase 2 的证据策略；优先复用 Phase 3 的硬件模型，但应可关闭并单独评估。

## 研究定位

Arbor 已探索 Hypothesis Tree Refinement，ShinkaEvolve/AlphaEvolve 已探索程序进化。潜在创新是将**版本搜索结构**与**可验证的机制假设图**分离，使用受控干预及成本敏感的实验设计识别共享瓶颈、交互作用和可组合优化，而不是简单增加树分支。

H4.1：机制图能降低重复探索与无效分支。

H4.2：选择能区分竞争解释的干预实验，比仅按预测性能挑选候选更快发现真实瓶颈。

H4.3：显式估计优化交互效应，可提升组合优化最终收益，减少盲目合并导致的退化。

## 4.1 双图表示

- Version DAG：Git commit/worktree 及可组合修改的继承关系；保持 lineage，不强制修改原 Git 模型。
- Scientific Hypothesis Graph：假设、机制变量、干预、环境、观测和证据；关系带方向、适用范围、证据来源、置信度及状态。

建议节点：Hypothesis、Mechanism、Intervention、Condition、Experiment、Observation、Constraint、Outcome。关系：supports、refutes、depends_on、conflicts_with、synergizes_with、shares_mechanism、transfers_to。

语义关系不是已证实因果边。区分 proposed、supported、refuted、inconclusive；对于因果计算，仅在明确识别假设和受控设计的局部模型中使用 DAG/因果图。一般证据图可包含相互引用，不把任意有向边解释为因果关系。

```yaml
hypothesis_id: H-002
claim: offload transfer dominates latency for a given workload
scope:
  model_hash: example
  device_profile: example
  workload_signature: example
competing_hypotheses: [H-003, H-004]
predicted_observations: []
intervention_candidates: []
evidence_ids: []
status: proposed
```

## 4.2 主动区分竞争假设

例：W4A8 比预期慢。H1 反量化慢、H2 CPU offload 限制、H3 launch 过多。候选实验包括独立 quantized GEMM、固定权重驻留、改变同步/融合策略、采集时间线。根据各假设对观测的预测分布、成本和可行性，优先选择能最大区分竞争解释的动作。

$$a^*=\arg\max_{a\in\mathcal A_{feasible}}\frac{I(H;Y\mid a,S)}{\epsilon+C(a)}$$

实际决策可加入 Phase 2 效用项。使用受控变量，预声明干预、测量指标、可能混杂因素；无法隔离干预时标记证据不足。图更新必须基于结构化实验结果，LLM 只能提出关系或解释，不能自行将关系晋升为已验证。

## 4.3 组合搜索与交互

对优化 A/B 使用同一 baseline、相同输入、相同测量条件的 2×2 因子实验：00、10、01、11。定义统一效用 U（如负对数延迟，且质量约束全部通过），交互项：

$$\delta_{AB}=U_{11}-U_{10}-U_{01}+U_{00}.$$

正/负交互依赖效用尺度；同时报告原始延迟与资源数据、配对置信区间。冲突时不直接合并 Git 分支，先审查前提及代码兼容性。仅在相同作用范围比较，禁止把不同模型、seed 或硬件数据直接代入交互估计。

案例：INT4 量化与 2:4 稀疏化可能使用不同格式和算子；Kernel Fusion 与 Prefetch 可能改变 overlap；剪枝改变 Shape 可能影响 Tensor Core 效率。先低成本验证兼容性，再执行组合实验。

对大组合空间使用结构约束、分数因子设计（明确 aliasing）、稀疏交互模型或 MCTS/Bayesian search。前期仅测试少量 pairwise interaction，不做全量指数枚举。候选淘汰记录原因与适用边界。

## 4.4 Graph-driven search

搜索单元为带机制、证据、成本和实现前提的候选，而不是单个自然语言 prompt。结合 novelty、预测收益、信息增益、风险及计算成本选择候选。保留多样化 Pareto 前沿；防止所有搜索过早收敛于同一机制。发现共享失败原因后，对同类候选先检查该条件，而非全盘禁止所有变体。

Coordinator 负责维护全局策略，Engineer 顺序或少量并发执行，不增加常驻 Agent。Reviewer 仅对高风险因果结论、组合冲突及最终晋升进行审查。

## 接口建议

`HypothesisGraphPolicy` 消费 EvidencePolicy 与 HardwareModel 的观测；提供 propose、select_intervention、update_evidence、propose_combinations、prune、explain_decision。初期采用 SQLite/JSON 边表及版本化 schema，无需独立图数据库，也不提前实现跨项目 Memory。

## 里程碑

| M | 内容 |
|---|---|
| M4.0 | Version DAG/机制图契约、证据状态和固定基线 |
| M4.1 | 竞争假设与主动干预选择，合成可控瓶颈验证 |
| M4.2 | Pairwise 交互实验、组合前提、图更新与审计 |
| M4.3 | Graph-driven search、预算控制与多样性策略 |
| M4.4 | H3/系统优化任务及未见任务对照、因果结论审查 |

## 评价与验收

对照：线性 Loop、随机/贪心、等预算假设树、MCTS、进化搜索（可复现 Arbor / ShinkaEvolve 思路）；同一模型与 GPU/Token/墙钟预算。用带已知因果瓶颈的合成任务测诊断准确率，再使用真实模型任务验证实际效用。

指标：定位正确机制所需实验数、错误因果结论率、重复实验比例、组合收益、预算-收益曲线、graph maintenance 成本、候选多样性、最终复现率。

消融：无机制关系、无干预信息增益、无交互、无硬件预测、固定树搜索；同时衡量 false-pruning。

验收：每个已支持的机制结论可追溯证据与适用范围；合并后的方案独立复测；图不允许绕过 Phase 1 预算和质量 Gate；未验证因果关系不能作为事实发布；关闭图策略时能回到 Phase 2/3。

风险：图建模开销、LLM 产生错误关系、未观测混杂、干预不可独立、交互依赖效用尺度、组合爆炸。以简单局部图开始；不要宣称所有真实系统因果效应都可识别。

参考：[Arbor](https://arxiv.org/abs/2606.11926)、[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)、[AlphaEvolve 架构](https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/architecture-and-workflows)。另检索 active causal discovery、Bayesian experimental design、factorial design、combinatorial optimization。
