# `M5-L1-02`: `md_velocity_verlet_fire_step`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L1`（P2，昇腾高适配 Batch1）
- **来源模型与代表工作**：NVIDIA ALCHEMI / `nvalchemiops`、TorchSim (*2025*)、华为 `MindSPONGE`

## 数学定义

分子动力学时间步积分与结构弛豫融合更新算子，在单次访存中对 $N$ 个粒子的坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、速度 $\mathbf{v} \in \mathbb{R}^{N \times 3}$、受力 $\mathbf{F} \in \mathbb{R}^{N \times 3}$ 与逆质量 $m^{-1} \in \mathbb{R}^{N}$ 执行同步更新，消除小 Kernel 调度延迟。支持三种标准模式（由 `mode` 指定）：

1. **`verlet`（Velocity Verlet 第一阶段：半步速度推进 + 全步坐标漂移）**：
   $$\mathbf{v}_{\text{new}} = \mathbf{v} + \frac{\Delta t}{2} m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r} + \Delta t \, \mathbf{v}_{\text{new}}$$
2. **`verlet_kick`（Velocity Verlet 第二阶段：受力更新后的后半步速度推进）**：
   $$\mathbf{v}_{\text{new}} = \mathbf{v} + \frac{\Delta t}{2} m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r}$$
3. **`fire`（Fast Inertial Relaxation Engine，Bitzek et al., *PRL 2006*）**：
   计算全局功率 $P = \sum_{i=0}^{N-1} \mathbf{F}_i \cdot \mathbf{v}_i$、全局范数 $\|\mathbf{F}\|_2$ 与 $\|\mathbf{v}\|_2$：
   - 若 $P > 0$（沿能量下降方向加速）：
     $$\mathbf{v}_{\text{mix}} = (1 - \alpha)\mathbf{v} + \alpha \frac{\|\mathbf{v}\|_2}{\|\mathbf{F}\|_2 + 10^{-12}} \mathbf{F}, \qquad \mathbf{v}_{\text{new}} = \mathbf{v}_{\text{mix}} + \Delta t \, m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r} + \Delta t \, \mathbf{v}_{\text{new}}$$
   - 若 $P \le 0$（越过极小点，清空惯性速度并减半步长 $\Delta t_{\text{dec}} = 0.5\Delta t$）：
     $$\mathbf{v}_{\text{new}} = \Delta t_{\text{dec}} \, m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r} + \Delta t_{\text{dec}} \, \mathbf{v}_{\text{new}}$$

当周期盒边长 `box_len > 0` 时，对更新后的坐标施加周期盒包裹：
$$\mathbf{r}_{\text{new}} \leftarrow \mathbf{r}_{\text{new}} - L \left\lfloor \frac{\mathbf{r}_{\text{new}}}{L} \right\rfloor \in [0, L)^3$$

## 契约与物理性质
- **辛守恒与时间可逆性**：交替调用 `verlet` $\to$ 力评估 $\to$ `verlet_kick` 构成完整二阶辛 Velocity Verlet 积分器，对谐振子等保守系统严格时间可逆且无长期能量漂移。
- **能量单调弛豫**：`fire` 模式利用全局功率判据自动对齐速度与力方向并在 $P \le 0$ 时重置速度，快速收敛至势能极小点。
- **优化提示**：`verlet` / `verlet_kick` 为纯访存受限逐点融合；`fire` 需一次全局规约（$P, \|\mathbf{F}\|_2^2, \|\mathbf{v}\|_2^2$）融合一次向量更新，重点消除多余 HBM 往返。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L1-02` · `md_velocity_verlet_fire_step`（CANN 原型名：`MdVelocityVerletFireStep`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L1`** · 优先级 `P2` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Launch_Bound` · 求导要求：`Forward_Only` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`MD;Materials` · 潜在服务套件：`MindSPONGE;MindChemistry` |
| **从哪来（代表论文 / 项目）** | NVIDIA ALCHEMI / nvalchemiops & TorchSim (2025) — 消除 MD 积分步小 Kernel 调度延迟 |
| **源模型与关联库 / Issues** | 源模型：`TorchSim, MindSPONGE` · 关联库/Issue：`nvalchemiops` |
| **遴选理由** | nvalchemiops专门融合的MD积分与优化步, 适合作为L1轻量化补充 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `nvalchemiops`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`pos` (['float32'], shape: `[N, 3]`); `vel` (['float32'], shape: `[N, 3]`); `forces` (['float32'], shape: `[N, 3]`); `inv_mass` (['float32'], shape: `[N]`)
  * **输出（Outputs）**：`pos_new` (['float32'], shape: `[N, 3]`); `vel_new` (['float32'], shape: `[N, 3]`)
  * **属性（Attrs）**：`dt` (default=`0.002`); `alpha` (default=`0.1`); `mode` (default=`verlet`); `box_len` (default=`0.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.0005` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
