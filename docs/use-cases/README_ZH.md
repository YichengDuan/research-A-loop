# ResearchLoop 使用案例

[English](README.md) · [简体中文](README_ZH.md) · [项目首页](../../README_ZH.md)

这四个示范用来练习阅读日志、复核决策和识别过度解读。数字只描述对应的运行，无法据此证明普遍的性能优势或生物学机制。论文样稿演示怎样从文字追溯到记录，未经学术同行评议。

从仓库根目录执行命令。装好依赖后，四个练习都可离线完成，无需 GPU，也不消耗智能体额度。请使用 Python 3.11 或更高版本。写作练习还需要 Git 和 uv，先执行 `uv sync --frozen`。两种语言共用同一份英文日志、证据和论文样稿。

| 练习 | 核查重点 | 实际运行所需条件 |
|---|---|---|
| [回放早停规则](#什么时候该停止搜索) | 提前停止会漏掉哪些已采纳的改动？ | CPU 示例需要 Codex ACP |
| [比较训练改动](#训练代码改完后要不要保留) | 种子和训练时长是否匹配？ | CUDA、PyTorch、WikiText-103、Codex ACP 和 Antigravity |
| [核查论文样稿](#怎样从实验记录写出可核查的英文初稿) | 这句话选对了参照对象吗？ | 写作需要 Antigravity，可选 SCI-Skills |
| [评估冠层返青模型](#冷量能解释森林返青吗) | 预测误差变小能否解释生物学机制？ | PhenoCam、Daymet、CUDA、PyTorch、Codex ACP、Claude Code 和 Antigravity |

## 什么时候该停止搜索

[English](README.md#stop-a-search) · [简体中文](README_ZH.md#什么时候该停止搜索)

回放十次已有运行。输出里的 `k` 表示连续多少轮没有改进就停止。看节省时间的同时，也要看 `lost`，即漏掉的有效改动数。

```bash
python3 scripts/phase10_patience.py
```

**如何读结果。** 当 `k=1` 时，回放会漏掉 Phase 8 的一次采纳。当 `k=2` 时，原记录中的采纳全部保留。回放假定此前的提案不变，真实运行中智能体可能选择其他路径。

另一个[双任务示例](../phase10/RESULTS.md)同时调整了多项设置。最终得分持平，合计耗时从 449.55 秒降至 282.21 秒。每个设置在每项任务上只运行一次，训练对照组计时截至复审暂停。无法单独算出早停节省了多少时间。

**哪里需要人判断。** 先看暂停原因。统计不确定时可以考虑补测，正确性疑问需要查明原因。要[试跑 CPU 示例](../../README_ZH.md#用-cpu-试跑-phase-10消耗-acp-额度)，先在[配置](../../examples/toy-cpu/researchloop-acp.yaml)中设置预算和 `budget.no_progress_iterations`。

## 训练代码改完后要不要保留

[English](README.md#compare-training-code) · [简体中文](README_ZH.md#训练代码改完后要不要保留)

在 [WikiText-103 示例](../phase11/RESULTS.md)中，Codex 提出改动，Antigravity 修改训练代码，另一个 Codex 会话复审。下面直接读取已有测量，先计算每对验证集每字节比特数（BPB）的相对降幅，再对每次改动的两组降幅取平均。BPB 越低越好。

```bash
python3 - <<'PY'
import json
from pathlib import Path
from statistics import mean

records = json.loads(Path("docs/phase11/paper/evidence.json").read_text())
for decision, pairs in [("D1", [("E5", "E6"), ("E8", "E7")]),
                        ("D2", [("E12", "E13"), ("E15", "E14")])]:
    gains = []
    for ref_id, cand_id in pairs:
        ref, cand = records[ref_id], records[cand_id]
        assert ref["arm"] == "ref" and cand["arm"] == "cand"
        assert ref["budget_seconds"] == cand["budget_seconds"] == 300
        a, b = ref["metrics"], cand["metrics"]
        assert a["seed"] == b["seed"]
        gains.append(100 * (1 - b["val_bpb"] / a["val_bpb"]))
    print(decision, records[decision]["final"], f"{mean(gains):+.2f}%")
PY
```

| 记录中的决策 | 平均降幅 | 如何理解 |
|---|---:|---|
| D1 接受 | 8.80% | 多项改动一起运行，无法区分各自贡献。 |
| D2 拒绝 | 0.20% | 未达到 0.5% 门槛，区间包含零，效果仍不确定。 |

**哪里需要人判断。** 每次改动只在一张 GPU 上测了两组完整配对，未使用测试集。这两轮都无需人工裁定。以后若遇到 `needs_human`，先核对[代码差异](../phase11/changes)、约束和复审意见，再决定是否覆盖。按[训练指南](../phase11/README.md#start-a-fresh-run)另建任务仓库，保持评估程序不变。在另一终端设置相同的配置路径，用 `researchloop journal -c "$cfg" --watch -o JOURNAL.md` 跟踪决策。

## 怎样从实验记录写出可核查的英文初稿

[English](README.md#draft-a-paper) · [简体中文](README_ZH.md#怎样从实验记录写出可核查的英文初稿)

先用 CPU 模拟任务生成英文日志，导出证据快照。预览会写出 `evidence.json` 和 `provenance.json`，不调用模型。

```bash
demo=$(mktemp -d)
examples/setup_example.sh toy-cpu "$demo/repo"
cfg="$demo/repo/researchloop.yaml"
uv run researchloop run -c "$cfg"
uv run researchloop journal -c "$cfg" -o "$demo/JOURNAL.md"
uv run researchloop paper -c "$cfg" --prepare-only -o "$demo/preview"
ls "$demo/preview"
```

**如何读结果。** 在[英文写作示范](../phase11/paper/manuscript.md)中找到吞吐量比较，再看[记录](../phase11/paper/evidence.json)里的 D2。与更早的检查点比较，增幅为 9.57%。匹配种子后，平均增幅只有 0.90%。即使引用能打开，也要判断哪一种比较能回答问题。

**哪里需要人判断。** 核对参照对象、引用和不确定性。[生成记录](../phase11/paper/provenance.json)用于追溯写作输入。智能体复审不能代替学术同行评议。

实际写作时，将 `cfg` 指向自己的任务，在新目录中预览并检查私密内容。按[写作指南](../phase11/README.md#draft-from-recorded-evidence)用 `--study` 提供方法和已核实的文献，也可用 `--skill` 指定写作指南。移除 `--prepare-only` 后会重新取快照，将所选内容发送给 Antigravity 并消耗额度。若实验还在运行，两次快照可能不同。写作不会改变实验决策，也不会自动投稿。

## 冷量能解释森林返青吗

[English](README.md#predict-spring-green-up) · [简体中文](README_ZH.md#冷量能解释森林返青吗)

用[植物物候示例](../phase12/RESULTS.md)练习区分预测与解释。Codex 提出改动，Claude 实现，Antigravity 复审。[英文日志](../phase12/JOURNAL.md)记录了每轮决策。

下面用各地理区块的汇总值复算平均绝对误差，按区块内的站点数加权。输出中 `gain` 为正，表示相对纯积温模型减少了多少天的误差。

```bash
python3 - <<'PY'
import json
from pathlib import Path
cells = json.loads(Path("docs/phase12/cells.json").read_text())
joint = [c for c in cells if c["split"] == "joint"]
sites = sum(c["sites"] for c in joint)
mae = {m: sum(c["sites"] * c["mae"][m] for c in joint) / sites for m in joint[0]["mae"]}
for model, days in mae.items():
    print(model, round(days, 2), "gain", round(mae["heat"] - days, 2))
PY
```

**如何读结果。** 同时留出区域和年份的样本只有 6 个地理区块、42 个站点年。纯积温模型的误差为 11.31 天，保留模型为 6.46 天。保留模型平均仍提前 5.25 天。去掉冷量并重新拟合后，仅一条预测发生变化，误差为 6.52 天。

**哪里需要人判断。** 搜索前划定留出年份和地点，锁定模型后再评分。日照长度同时关联日期和纬度。仅凭这个小示例无法判断暖冬是否推迟返青。见[运行指南](../phase12/README.md)、[数据来源](../phase12/CREDITS.md)和[英文写作示范](../phase12/paper/manuscript.md)。
