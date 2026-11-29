# Phase 6 — Resource-Constrained Recursive Self-Improvement

状态：长期研究规划。依赖可靠 Runtime、可重复的 Benchmark、可信独立评估与前面阶段的可插拔策略。不得在当前 Phase 1 中实现。

暂定论文方向：*Resource-Constrained Recursive Self-Improvement of Autonomous Research Systems*。

## 研究问题与差异化

AIDE² 等工作已经研究科研 Agent 修改自身 Harness 和搜索策略，程序进化系统也已有长期迭代。仅能修改自身源码不是新贡献。ResearchLoop 的潜在创新是：在受控资源预算下，让系统改进自身科研决策效率，使用独立评价检验迁移收益，同时计入自我改进所花费的全部成本。

H6.1：通过对科研策略的离线回放与真实 held-out 任务验证，Meta Loop 能获得跨任务可迁移的科研效率提升。

H6.2：计入策略搜索、评估与部署成本后，跨多任务的累计净收益优于静态最优配置。

H6.3：在不增加常驻 Agent 数量的情况下，递归改进能够维持可靠性和资源约束，并在多个世代持续产生可证实收益。

## 6.1 多时间尺度 Loop

```mermaid
flowchart TD
  M[Meta Loop: propose research policy] --> P[Middle Loop: select research actions]
  P --> I[Inner Loop: implement, experiment, evaluate]
  I --> P
  P --> E[Independent held-out evaluation]
  E --> G{Promotion gate}
  G -->|pass| V[Versioned policy promotion]
  G -->|fail| R[Reject or rollback]
  V --> M
  R --> M
```

Inner Loop 优化模型、Kernel 或系统代码。Middle Loop 优化假设选择、保真度、预算、诊断与 Harness 路由。Meta Loop 生成并评估新的科研策略。Trusted Kernel 独立管理权限、硬预算、评价集、晋升与回滚。

## 6.2 可变与不可变边界

| 可变候选（隔离分支） | 受保护对象（Meta Agent 不可修改） |
|---|---|
| 搜索/评分 policy | 真实评价程序、测试数据及评分标准 |
| 保真度、诊断、路由 policy | 资源上限、访问权限、凭据 |
| Role prompts、任务分工 | 晋升门槛、日志与证据 |
| 经验召回与排序 policy | 预算会计与任务终止规则 |
| 合法策略参数/插件 | Trusted Kernel、独立评估执行环境 |

限制策略 API 可调用能力；仅在沙箱运行候选策略；明确测试数据和生产状态不可访问。由授权用户/可信控制平面晋升策略版本。不能通过自我修改改变约束、绕过审批、扩大权限、隐藏资源消耗或修改评价标准。需要操作系统级隔离而不是仅 Git Worktree。

## 6.3 Meta optimization protocol

1. 从历史 DecisionTrace 中识别高成本失败、低保真误判、错误路由或冗余诊断。
2. 生成最小策略变更（单一明确假设），提交 `PolicyCandidate`，包含 diff、预期收益、风险、兼容范围和回滚版本。
3. 静态检查、确定性 replay、Mock 与对抗测试；日志 replay 对未曾执行的动作缺乏反事实观测，不能当作真实因果收益证明。
4. 在独立开发任务上运行小预算候选；保留探索/评估预算，不挑选最容易的任务。
5. 冻结候选后进入 held-out promotion set，以独立 Runtime 运行，使用相同模型、硬件、预算、多 seed。
6. 依据预注册门槛、鲁棒性和总成本晋升；若失败，保留旧策略，记录失败。
7. 晋升后以影子模式或小范围试运行，出现可靠性下降立即回滚。多轮 meta 评估需防止反复使用同一 held-out 集造成适应性过拟合；采用轮换评估/隔离最终测试集。

初期只允许修改配置、Prompt 和显式插件，不允许自动改整个 Runtime。可以用同一 Coordinator/Engineer/Reviewer 分时承担 Meta 工作，不增加常驻 LLM Agent。

## 6.4 净科研收益与 RSI 判定

在任务 k 上记录约束合格的最优效用 U_k 和成本向量 C_k；策略优化本身的 GPU/Token/墙钟开销记为 C_meta。

$$J(\pi)=E_{task,seed}[U_{best}(\pi;B)]-\lambda C_{total}(\pi)$$

实际评价同时报告固定预算收益、time-to-target 及不同资源的独立成本，不依赖单一任意权重。计算累计策略开发成本的盈亏平衡任务数：当每任务节省资源为正时，估计回收期；若无法节省，则明确未达到 break-even。

RSI 证据要求连续多代已晋升策略在新任务上的效率变化，而不是单次 Prompt 改进。比较等总预算下的静态 policy、人工调参、非递归搜索、一次性 meta 优化与递归版本；画出世代-收益及累计预算曲线。不得声称无限自我改进；可能饱和、退化或领域迁移失败。

## 6.5 里程碑

| M | 内容 |
|---|---|
| M6.0 | 冻结 Trusted Kernel、评估协议、隔离边界；安全审计 |
| M6.1 | PolicyCandidate 版本化、离线 replay、回滚和资源记账 |
| M6.2 | 对单个 policy 进行一次性 meta 优化与独立验证 |
| M6.3 | 多世代递归改进；开发/晋升/最终测试集隔离 |
| M6.4 | 跨任务迁移和累计净收益；对照与消融 |
| M6.5 | 受控试运行、可靠性监控、失败分析与研究报告 |

## 评价、验收与风险

指标：固定预算 held-out 收益、达到目标的资源时间、meta 开销、晋升率、错误晋升、策略回滚率、可靠性、跨任务迁移、各世代的净收益、是否达到盈亏平衡。用完整运行时间及所有 Agent 调用核算成本。

消融：无独立验证、仅用于离线的无独立验证对照不得部署；无记忆、无 World Model、无图、无多时间尺度、固定路由。基线可参考 AIDE²，但需以真实可用实现及相同任务协议为准。

工程验收：策略无法修改评价/权限/预算；失败候选不会进入稳定版本；崩溃、预算超限与退化可停止或回滚；版本与评估完整追踪；人工能终止；关闭 Meta Loop 后保持普通科研 Runtime。

研究风险：奖励黑客、测试泄漏、长期持有评估集、meta 成本高于收益、策略复杂度累积、少样本虚假提升。只有独立评估结果支持时才接受 RSI 主张；负结果需记录。

参考：*Recursive Self-Improvement of AI Research Agents*（AIDE²，https://arxiv.org/abs/2609.26457）、[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)、[Outerloop](https://github.com/outerloop-science/outerloop)。启动时核查最新论文及实现。
