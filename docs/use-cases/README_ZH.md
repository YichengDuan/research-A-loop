# ResearchLoop 使用案例

[English](README.md) · [简体中文](README_ZH.md) · [项目首页](../../README_ZH.md)

下面四个案例都可以先离线检查。命令从仓库根目录执行。项目以英文为主，实验日志、复审记录和论文保留英文，中文导读说明如何运行、如何判断，以及何时需要人工介入。

## 什么时候该停止搜索

调参很早就找到了好配置，后面几轮却反复试相似的参数。可以先回放历史，看看提前停止会漏掉多少次有效改进。

```bash
python3 scripts/phase10_patience.py
```

同时看节省的时间和 `lost`。在这十次历史运行中，连续一轮没有进展就停，会漏掉一次有效改进。等两轮再停，没有漏掉已观察到的改进。回放假定之前的提案不变。

- **迁移到自己的任务。** 参考 [CPU 配置](../../examples/toy-cpu/researchloop-acp.yaml)，按历史设定 `budget.no_progress_iterations`，同时记录最终得分、总耗时和 GPU 时间。真实 CPU 示例会消耗 Codex ACP 额度。
- **实际结果。** [两项 GPU 试验](../phase10/RESULTS.md)中，多项优化合用后最终得分持平，合计耗时从 449.55 秒降到 282.21 秒。每个设置只跑了一次。另一次探索多花 85 秒，找到了更好的训练配置。
- **人工介入。** 训练对照组在建议接受与复审意见冲突时暂停，计时也到此为止。若只是统计不确定，可在预算内补测。若涉及正确性，应先核查代码和评估条件。

## 训练代码改完后要不要保留

[WikiText-103 实验](../phase11/RESULTS.md)只允许修改训练代码。Codex 提出假设，Antigravity 实现，另一个 Codex 会话复审。每次都用同一种子重新训练对照和候选，每侧限时 300 秒。

用[离线复算示例](README.md#compare-training-code)直接读取公开记录，无需下载数据或模型。每对先算验证集 BPB 的相对降幅，再对两对取平均。

| 决策 | 平均降幅 | 判断 |
|---|---:|---|
| D1 接受 | 8.80% | 位置编码和优化器等改动一起有效，尚无法拆分各项贡献。 |
| D2 拒绝 | 0.20% | 相对第一版未达到 0.5% 门槛，区间跨过零，效果仍不确定。 |

按[训练指南](../phase11/README.md#start-a-fresh-run)准备 CUDA、PyTorch、数据和两个 ACP 工具。可直接查看[两份改动](../phase11/changes)。在另一个终端设置同一个配置路径，用 `researchloop journal -c "$cfg" --watch -o JOURNAL.md` 跟踪过程。

**人工介入。** 本次两轮都无需人工裁定。遇到 `needs_human` 时，先核对改动、约束和复审理由，再决定是否覆盖。这里只测了单卡验证集，泛化表现仍需独立测试。

## 怎样从实验记录写出可核查的英文初稿

先按[离线示例](README.md#draft-a-paper)运行 CPU 模拟任务，查看日志和证据快照。已有真实任务时，令 `cfg` 指向其配置，并为每次导出选择新目录。

```bash
uv run researchloop journal -c "$cfg" -o JOURNAL.md
uv run researchloop paper -c "$cfg" --prepare-only -o preview
```

预览不调用模型。先检查记录是否含有私密内容。按[写作指南](../phase11/README.md#draft-from-recorded-evidence)用 `--study` 提供方法和已核实的参考文献，也可用 `--skill` 接入 SCI-Skills。移除 `--prepare-only` 后，程序会重新取快照，把所选内容发送给 Antigravity 并消耗额度。若实验仍在跑，两次快照可能不同。写作不会改变实验决策或自动投稿。

**人工介入。** 对照[原始测量记录](../phase11/paper/evidence.json)逐条核查。例如 D2 提到吞吐量提高 9.57%，参照的是更早的检查点，匹配种子后平均只提高 0.90%。[英文初稿](../phase11/paper/manuscript.md)已区分两种口径。[生成记录](../phase11/paper/provenance.json)可追溯写作输入，后续编辑、引用和结论仍需作者核实。

## 冷量能解释森林返青吗

[植物物候试验](../phase12/RESULTS.md)将相机记录的冠层返青日期与逐日气象匹配。Codex 提出假设，Claude 实现模型，Antigravity 复审。可以直接查看[英文日志](../phase12/JOURNAL.md)，或按[离线示例](README.md#predict-spring-green-up)读取结果。

在新区域和新年份同时留出的 42 个站点年中，积温模型的平均绝对误差为 11.31 天，加入冷量和日照调节后降至 6.46 天。不过，去掉冷量并重新拟合后，只有一条预测改变。保留模型平均仍提前 5.25 天。现有证据不足以判断暖冬是否会推迟返青。

**人工介入。** 研究开始前确定观测指标和留出范围，锁定模型后再评分。解释时要考虑日照长度与日期、纬度的关联。见[运行指南](../phase12/README.md)、[数据来源](../phase12/CREDITS.md)和[英文初稿](../phase12/paper/manuscript.md)。
