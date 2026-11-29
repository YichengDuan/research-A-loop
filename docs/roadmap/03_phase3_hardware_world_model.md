# Phase 3 — Hardware World Model

状态：待 Phase 2 验收后开展。暂定论文方向：*Hardware World Models for Mechanism-Guided Autonomous AI Systems Optimization*（与 Phase 4 联合）。

## 研究问题

KernelAgent、AutoKernel 等已有硬件反馈及 Profiling 驱动优化；主动 Profiling、Roofline、DAG 性能模型也已有大量工作。我们的候选贡献不是再做一个 profiler wrapper，而是让科研 Loop 使用可校准的跨层级预测模型，联合选择反事实优化、诊断动作、实验保真度与资源配置。

H3.1：以解析执行模型和少量实测校准为基础，比仅依赖 LLM 或单算子 Roofline 更准确预测异构 GPU + CPU Offload 场景的端到端收益。

H3.2：在相同实验预算下，反事实预测和主动诊断能减少无效 GPU 实验，并降低因局部收益无法迁移至完整模型产生的误判。

H3.3：跨 Shape、模型、硬件的预测可通过少量校准迁移，且对分布外条件提供可靠的不确定性提示。

## 3.1 跨层级状态表示

| 层级 | 状态/特征 |
|---|---|
| 模型 | 架构、层数、权重 dtype、参数/激活尺寸、输入帧/步数 |
| 算子图 | FLOPs、bytes、Shape、布局、依赖、可融合性 |
| Kernel | 算法、指令类型、Tensor Core、寄存器、occupancy、cache、stall |
| 内存 | VRAM、HBM/GDDR、L2、RAM、offload、pinning、预取、峰值驻留 |
| 系统 | GPU UUID、PCIe 实际链路、CPU/NUMA、系统内存带宽、磁盘、P2P 可用性 |
| 动态 | 时钟、功耗、温度、实际竞争、异步 stream、同步事件 |

区分静态能力、实测持续带宽、瞬时状态与未观测变量。不得以理论 TFLOPS 代替测量结果。驱动、CUDA/PyTorch、Kernel、数据布局、设备及拓扑变化均可能影响模型有效性。

当前环境例：RTX 3070 Ti 8GB + RTX A2000 Laptop 8GB、异构 PCIe、无 NVLink；双 GPU 实际通信路径及带宽以测量为准。不要硬编码设备型号或之前测试的数值。

## 3.2 解析模型 + 残差校准

执行表示为带资源约束的 DAG。节点为 Kernel、H2D/D2H、设备间传输、CPU 执行、磁盘读取及同步事件。边表示真实依赖；资源约束描述共享 stream、计算单元、内存控制器、PCIe 链路等。重叠仅在依赖与并发能力允许时计算，不假设所有计算/传输可完全重叠。

初始估计：

$$t_i \approx \max(F_i/P_{eff,i},B_i/W_{eff,i})+t_{launch,i}+t_{extra,i}$$

这只是近似单节点模型；计算/访存重叠不足、反量化及特殊指令需要额外校准。端到端时间使用资源约束的调度模拟，而非简单相加或无资源约束的最长路径：

$$\hat T(x)=T_{schedule}(DAG,x)+g_\theta(x).$$

其中 g 是小型残差预测器，先从正则化回归、分层模型或高斯过程开始。输出预测区间和假设，不允许预测值代替最终实测值。VRAM 由 tensor 生命周期、allocator 保留量、workspace、权重/激活驻留策略估计；用观测峰值校准并保留安全余量。

## 3.3 Counterfactual Hardware Reasoning

对候选优化构建可验证的 intervention：

- INT8 → INT4：权重体积、反量化成本、实际 GEMM 内核选择及格式转换。
- Dense → 2:4：稀疏算子可用性、元数据、格式、布局、精度、转换及收益。
- AdaLN 压缩：模型权重读取、算子改变、质量误差。
- Attention 优化：局部加速、输入长度依赖、全模型收益及瓶颈迁移。
- CPU offload/prefetch：传输量、重叠条件、CPU 内存峰值与 PCIe 竞争。
- 增加异构 GPU：分配比例、同步、P2P/Host staging、通信收益平衡。

反事实预测返回 baseline、candidate、预计 latency/VRAM、置信区间、主要瓶颈、依赖假设、推荐实测。预测不确定性高时不得武断淘汰。对被淘汰候选进行抽样验证以估计漏掉有效方案的比例。

示例（仅说明计算）：Attention 占总时间 30%，Kernel 加速 3 倍且新增 5% 基线耗时，则简化 Amdahl 模型 T'/T = 0.70 + 0.10 + 0.05 = 0.85，约 1.18×；实际 DAG 重叠和新瓶颈可能改变结论。

## 3.4 Active Hardware Diagnosis

将 profiling 视作可选择的科研动作：

| 竞争解释 | 诊断动作 |
|---|---|
| PCIe / offload 限制 | timeline、传输时间、overlap、实际链路测试 |
| Memory-bound | DRAM throughput、L2 hit rate、访问布局 |
| Tensor Core 未充分利用 | 指令类别、occupancy、stall、算法选择 |
| Launch / 同步限制 | Nsight Systems timeline、CPU/GPU 同步与 launch 间隙 |
| VRAM/OOM | allocator snapshot、实际峰值、workspace、驻留生命周期 |

依据预期不确定性下降/诊断成本选择最小必要计数器集合。先轻量时间线，再按需采样详细指标。区分 profiler 开销下的 timing 与正常 Benchmark timing，不能混用。某些性能计数器可能需要额外权限，不自动修改系统权限。失败或指标缺失有清晰降级路径。

## 3.5 接口与产物

建议独立 `HardwareModel` 插件，消费 Phase 1/2 结构化实验结果：

```python
class HardwareModel:
    def observe(self, experiment, trace): ...
    def predict(self, workload, intervention, hardware): ...
    def diagnose(self, hypotheses, budget): ...
    def calibrate(self, measurements): ...
```

建议 schema：HardwareSnapshot、ExecutionGraph、ProfileObservation、Intervention、Prediction、CalibrationRecord；每个 prediction 绑定模型版本、硬件、输入、可信区间、训练/校准范围及 provenance。保留预测与实际误差，供离线分析，不引入长期跨项目记忆依赖。

## 里程碑

1. M3.0：冻结测量协议和工具版本，建立 GPU 拓扑发现与合成 microbench。
2. M3.1：解析 Roofline + DAG 基线，单卡算子与数据搬运校准。
3. M3.2：异构 GPU/CPU offload 的资源约束执行模型；验证不同传输模式。
4. M3.3：残差模型、置信区间、分布外检测。
5. M3.4：主动诊断策略接入 Phase 2，比较不同采样方案。
6. M3.5：小型 Transformer 与 H3 可运行子任务；预算允许再做完整模型。

## 对照与验收

Baselines：LLM-only prediction、静态 Roofline/Amdahl、无资源约束 DAG、固定全量 profiling、Phase 2 无 World Model、可复现的硬件反馈策略（KernelAgent / AutoKernel 等）。

评价：latency MAE/MAPE（近零值用绝对误差）、预测区间覆盖率与宽度、排序相关性、VRAM 预测误差、OOM 预测漏报、诊断准确率、误淘汰、profiling 成本、固定预算最终收益。按 workload/Shape/device 划分训练和测试，禁止同一配置微变体泄漏。

消融：无拓扑、无重叠、无残差、无主动诊断、无不确定性。比较跨设备小样本校准成本；如果没有其他硬件，明确跨硬件结果未验证。

工程验收：预测可审计，Profiler 不可用时仍可运行；预测不绕过真实评估；固定预算不突破；无额外常驻 LLM Agent；资源监测不会进入 CUDA 关键路径。统计收益以预注册阈值和独立实验判定，不以架构复杂度替代成果。

风险：计数器不可用、时钟热漂移、数据稀少、复杂 overlap 模型不可识别、预测器过拟合、profiling 反而浪费 GPU 时间。逐步扩大复杂度，优先解析模型，保留无模型回退。

参考：[KernelAgent](https://github.com/meta-pytorch/KernelAgent)、[AutoKernel](https://github.com/RightNow-AI/autokernel)、[Nsight Systems](https://docs.nvidia.com/nsight-systems/)、[Nsight Compute](https://docs.nvidia.com/nsight-compute/)。另检索 AutoProfiler、KernelPro、跨设备性能模型和主动实验设计相关工作。
