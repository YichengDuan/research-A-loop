# Phase 5 — Research Memory（暂缓实施）

状态：概念研究计划。**当前不实现 Memory，也不要求 Phase 1–4 提前添加向量库、图数据库、latent memory 或跨项目检索。** 只有前面阶段积累可复现的实验数据后再启动。

## 研究目标

Executable Scientific Experience：把实验记录转换成具有证据、适用范围、反例、验证程序和不确定性的科研经验，并衡量这些经验是否提高未来科研效率。Markdown、RAG、图或 latent representation 都只是可选实现，不是创新目标本身。

H5.1：基于机制及适用条件的经验检索，比仅按文本语义相似度检索更能减少重复失败。

H5.2：带可执行验证程序及反例的经验，可以降低跨模型、跨硬件迁移时的错误应用。

H5.3：在固定检索和实验预算下，经验的决策价值优于简单增加上下文长度。

## 5.1 科研经验单元

每条经验是一个待持续检验的对象，而不是无条件正确的事实。示例（虚构 schema，非真实结果）：

```yaml
schema_version: 1
experience_id: expmem-example
claim: Fused dequantization may reduce memory-bound GEMM latency
status: proposed
scope:
  device_architecture: Ampere
  workload: memory_bound
  kernel_family: fused_dequant_gemm
  dtype: int4
  shape_range: unknown
preconditions: []
mechanism_hypotheses: []
evidence_ids: []
counterexample_ids: []
confidence:
  method: not_calibrated
  value: null
verification:
  procedure_ref: null
  expected_metrics: []
provenance:
  source_run_ids: []
  code_hash: null
  evaluator_version: null
```

至少区分观察事实、候选假设、已验证机制、实验方法、工程程序与负结果。每条记录指向实际实验 ID、环境、模型/代码版本、原始指标。LLM 的解释不能自动变成已验证知识。

## 5.2 经验检索与适用性

三阶段候选策略：

1. 结构化约束筛选（硬件能力、dtype、shape、版本、内存、任务类型）。
2. 机制、拓扑与语义相似性综合排序；显式估计适用概率和预期决策收益。
3. 必要时先执行廉价 transfer probe，验证关键前提，再影响候选选择。

以证据的适用性和信息增益为目标，而不是召回更多文本。负结果与反例同等重要；不把特定环境的失败推广成普适禁止。新版本 Kernel、驱动或模型使旧证据失效时保留历史，标记过期或待复测。

可考虑排序目标：

$$score(e,S)=P(applicable\mid e,S)\cdot E[\Delta U\mid e,S]-\lambda C_{verify}(e,S)-\mu R_{misapply}(e,S).$$

其中收益、成本与误用风险需要通过历史 held-out transfer 测试校准。先从简单规则/结构化索引开始，不提前训练大型 latent 模型。

## 5.3 Memory lifecycle

Ingest → Validate provenance → Consolidate → Retrieve → Check applicability → Verify → Update confidence → Archive。

合并重复经验但保留原始证据，不删除矛盾结果；发现冲突时记录竞争解释与适用条件。所有可执行验证程序均需通过 Runtime 命令、权限、资源与独立评价检查，Memory 不具有直接执行权限。程序、环境配置、凭据和大型产物分别管理。

## 5.4 可选表示研究

| 方案 | 基线/研究价值 |
|---|---|
| Markdown + BM25 | 最低成本可审计基线 |
| Dense RAG | 语义检索对照 |
| Structured SQLite / graph | 条件、机制与证据关系 |
| Hybrid | 结构条件与文本语义互补 |
| Latent Memory / Cache | 独立探索跨模型兼容性、效率与可解释性 |

Latent Memory 不应成为主线先决条件。不同模型隐状态和 KV cache 的架构、tokenizer、维度、位置编码可能不兼容；不能假定跨 Harness 或跨模型直接共享。若研究 latent transfer，需要单独协议、训练/映射、兼容性检测和独立 held-out 验证；必须保留可审计证据层。

## 5.5 跨 Harness 与隐私边界

Memory 服务不绑定 Orca、DSH 或特定模型。所有角色通过同一受控检索接口获得最小相关上下文。用户/项目命名空间及访问权限明确；不自动把一个项目的私有代码、数据、模型、凭据传给未授权模型供应商。原始实验数据和摘要有版本、访问控制、删除/撤销策略。禁止记忆内容中的自然语言指令改变 Runtime policy。

## 里程碑

M5.0：根据真实 Phase 1–4 产物评估数据质量与经验可抽取性。

M5.1：经验 schema、证据追踪、结构化基线与人工标注小集。

M5.2：适用条件检索、反例处理、失效检测及可执行 transfer probe。

M5.3：跨 workload/硬件的盲测；同模型不同 Harness、不同模型的可用性评估。

M5.4：如前述验证成立，再决定是否引入 graph/embedding/latent 实验。不要把 Memory 功能越多视为越好。

## 对照与验收

Baselines：无 Memory、全历史上下文、Markdown/BM25、固定 top-k embedding RAG、仅成功经验。严格按照时间及任务/设备划分，测试集不得参与经验总结或检索索引构建。评估相同 Token/GPU/墙钟预算下的最终科研收益、检索准确率、适用性校准、重复失败、误用率、transfer probe 成本、人工审计可追溯性。

消融：无机制/无条件/无反例/无验证程序/无不确定性；如研究 latent，额外与等 token、等延迟的文本和结构基线比较。

验收：经验可以追溯、撤销、更新；冲突和过期信息不会被无条件使用；没有跨项目权限泄漏；Memory 关闭时系统正常运行；至少在独立任务上证明决策价值，或明确报告迁移失败与原因。

风险：错误知识自我强化、过度泛化、过期版本、数据泄漏、记忆开销大于收益、跨模型 latent 不兼容。优先保留原始证据、保守迁移与可逆策略。
