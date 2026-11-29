# Phase 2 — Adaptive Evidence Loop

状态：研究设计，Phase 1 完成并验收之后才开工。

暂定论文方向：*Budget-Aware Autonomous Research via Adaptive Evidence Acquisition*。

## 研究问题与差异化

Outerloop 解决可信科研 Kernel；pi-autoresearch 提供轻量循环、反复试错抑制与验证；多保真贝叶斯优化已有成熟方法。我们的潜在贡献是将**科研动作、证据保真度、Harness/角色选择与实际资源成本**放入统一决策，而非仅选择下一组超参数。

假设 H2.1：在相同 GPU、Token 与墙钟预算下，自适应证据获取比固定线性 Loop 产生更高的有效收益。

H2.2：根据候选类型学习低/高保真结果之间的关系，能减少完整实验次数，同时控制错误淘汰和错误接受率。

H2.3：证据触发的跨 Harness 审核比每轮固定审核更节省 Token，并保持错误检出能力。

以上均待证实，不宣称首创。

## 2.1 统一研究动作空间

设 S 为当前运行状态（仅使用本轮持久实验记录，不建设长期 Memory）。动作 a 包括 propose、implement、static-check、profile、measure、replicate、ablate、review、revise、prune、stop；f 为保真度，h 为授权 Harness/角色或确定性执行器，r 为可用资源配置。

候选选择目标（初始形式）：

$$
(a^*,f^*,h^*,r^*)=\arg\max_{a,f,h,r\in\mathcal{A}_{feasible}}\frac{\mathbb{E}[\Delta U]+\lambda I(H;Y\mid S,a,f,h,r)}{\epsilon+C(S,a,f,h,r)}.
$$

U 为满足正确性和质量约束后的效用；信息增益表示实验对竞争假设的不确定性降低。C 为归一化资源成本；保留独立的 GPU 时间、Token/费用、墙钟硬预算，不允许通过权重抵消硬约束。成本单位与归一化必须写入配置；未知 Token 用量标记未知，不假装为零。拒绝不可行候选。

初期采用规则 + 经验统计 + 小型 Bayesian/Thompson Sampling 模型；不要先训练大型策略网络。对预测不确定性进行校准；当证据不足或分布外时退化为固定保真度/人工决策。探索策略需预留完整验证预算，避免循环耗尽资源。

## 2.2 Dynamic Fidelity Ladder

| 层 | 典型实验 | 主要问题 |
|---|---|---|
| L0 | 静态分析、Shape、数学约束 | 是否可行 |
| L1 | 小 Tensor、数值检查 | 是否正确 |
| L2 | Microbenchmark、单算子/单 Block | 局部是否有效 |
| L3 | 部分推理、小分辨率/少帧/少步 | 初步 E2E 收益 |
| L4 | 完整生成 | 真实性能与质量 |
| L5 | Held-out 输入、多 seed、多场景 | 是否泛化、可复现 |

不固定每个候选的执行路径。估计 P(Y_full | Y_partial, x)，其中 x 包含优化类别、Shape、模型、设备及版本。通过成对的低/高保真测量学习相关性；对被筛掉的候选随机抽样做完整验证，估计 selection bias 与 false rejection。不能仅依据低保真加速率接受方案。任何最终 ACCEPT 均遵守 Phase 1 冻结指标和独立完整验证。

例如 H3：Attention microbenchmark 提升不一定转化为端到端收益，格式转换、CPU Offload、PCIe 与 VAE 阶段可能抵消收益。对于影响质量的剪枝/量化，低保真质量不可靠时直接进入高保真检查。

## 2.3 统计证据与 anti-thrash

- 同一输入/seed 的成对 baseline/candidate 测量，交替执行以降低热漂移和系统状态影响；warmup、同步、重复次数预先声明。
- 估计配对差异置信区间；仅在改进超过预先设定的最小实际收益且硬约束通过时接受。采用有界序贯检验或固定样本方案，避免反复 peek 造成显著性膨胀。
- 同一配置的重复测量估计噪声；不要用所有不同候选的差异估计纯测量噪声。
- 运行内 fingerprint：Git diff、模型/数据 Hash、环境、参数、seed、评价版本。完全相同的有效实验可复用；不稳定结果允许显式 replicate。
- 识别重复失败、无显著进展、同一错误类别的循环；触发有限重试、策略切换或停止。不把所有相似代码视为等价。

## 2.4 Evidence-Triggered Harness Collaboration

维持原三个逻辑角色。Coordinator 与 Engineer 保持最小协作；Reviewer 只在异常加速、数值/质量失败、冲突证据、高风险代码修改、重要最终晋升或需要独立审计时触发。

建模 Model × Harness × Role × Task 的条件表现：通过率、首次有效产物时间、Token/费用、重试次数、错误相关性。只在已配置授权的 Harness 中路由；小样本使用保守先验。相同模型/同类 Harness 不能自动视为独立审查。固定人工覆盖入口；不可为了提升策略得分而跳过必要安全 Gate。

## 接口与实现建议

独立可插拔 `EvidencePolicy`，消费 Phase 1 已有 events/results，不要求重写 Phase 1。建议新增内部契约（最终以实际仓库为准）：

```python
class EvidencePolicy:
    def propose_actions(self, state): ...
    def score(self, state, action): ...
    def choose(self, state, feasible_actions): ...
    def update(self, observation): ...
```

ActionSpec 包含 action、fidelity、role/harness、estimated_cost_vector、required_evidence、expected_utility、uncertainty、reason。DecisionTrace 记录候选集合、评分、约束、实际行动、后续观测，支持离线回放。冻结旧策略为 `linear_v1`，新策略作为显式配置项，随时回退。

## 开发里程碑

| 里程碑 | 内容 |
|---|---|
| M2.0 | Phase 1 基线验收；冻结 Benchmark 与日志格式 |
| M2.1 | 离线决策 replay、成本与不确定性记录、固定阶梯对照 |
| M2.2 | 配对统计验证、重复/停滞控制 |
| M2.3 | 学习保真度映射与采样审计 |
| M2.4 | 按需 Reviewer / Harness 路由 |
| M2.5 | GPU 小规模实验、对照消融与报告 |

## 对照、评价与验收

Baselines：Phase 1 linear；直接单 Agent；固定逐级验证；Successive Halving/多保真优化；固定 Reviewer；条件允许时复现 pi-autoresearch / Outerloop 的相关策略。

消融：去信息增益、去成本、固定保真度、固定路由、去 anti-thrash、去统计置信度。对所有方法使用相同任务与资源预算；单独报告 GPU 时间、Token、墙钟、人工介入及无效实验。

挑战目标：同收益 GPU 时间减少 50%、Token 减少 30%、无效实验减少 50%、重复失败减少 80%。这些是长期目标而非验收必达数值。阶段验收应要求有预注册的误差/收益阈值，held-out 任务上表现优于固定 Loop 或证明特定边界；负结果同样报告。

工程验收：可 replay、固定预算停止、未知成本不被当成零、无无限复测、禁用新策略可回到 Phase 1、Reviewer 不超过并发上限、最终评估不被策略绕过。

风险：低/高保真不相关、过拟合少量 H3 样本、统计可选停止偏差、Harness 成本估计不完整、策略开销超过节省。记录失败并保留固定策略回退。

参考：[pi-autoresearch](https://github.com/davebcn87/pi-autoresearch)、[Outerloop](https://github.com/outerloop-science/outerloop)、[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)。另系统检索 multi-fidelity Bayesian optimization、value of information、sequential testing、cost-aware routing。
