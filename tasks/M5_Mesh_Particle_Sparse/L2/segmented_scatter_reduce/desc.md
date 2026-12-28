# `M5-L2-03`: `segmented_scatter_reduce`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`（P0，昇腾挑战型 Batch2）
- **来源模型与代表工作**：PyTorch Geometric / `torch-scatter` (*Fey & Lenssen, ICLR Workshop 2019*)、GraphCast (*Science 2023*)、MACE (*NeurIPS 2022*)、MeshGraphNets (*ICLR 2021*)

## 数学定义

给定不规则变长邻域的特征张量 `src` $\in \mathbb{R}^{E \times C}$ 以及 CSR 段偏移索引 `row_ptr` $\in \mathbb{Z}^{N+1}$（满足 $0 = \text{row\_ptr}[0] \le \text{row\_ptr}[1] \le \dots \le \text{row\_ptr}[N] = E$），对每个目标段（节点）$i \in \{0, \dots, N-1\}$ 对应的边切片 $S_i = [\text{row\_ptr}[i],\, \text{row\_ptr}[i+1])$（度 $d_i = |S_i|$）执行变长分段规约，输出 `out` $\in \mathbb{R}^{N \times C}$：

- 若 $d_i = 0$（空段 / 孤立节点）：按 PyG / `torch-scatter` 标准约定，无论何种规约模式均有 $\text{out}[i, c] = 0$。
- 若 $d_i > 0$：
  1. `reduce = "sum"`：$\text{out}[i, c] = \sum_{e \in S_i} \text{src}[e, c]$
  2. `reduce = "mean"`：$\text{out}[i, c] = \frac{1}{d_i} \sum_{e \in S_i} \text{src}[e, c]$
  3. `reduce = "max"`：$\text{out}[i, c] = \max_{e \in S_i} \text{src}[e, c]$

## 契约与物理/数值性质
- **总和守恒**：在 `sum` 模式下，所有节点聚合后的全局特征总和严格等于边特征总和 $\sum_{i=0}^{N-1} \text{out}[i, :] = \sum_{e=0}^{E-1} \text{src}[e, :]$。
- **幂律度分布与空段鲁棒性**：真实科学图（分子图、非结构化网格、二十面体网格）常含孤立节点（$d_i = 0$）与高度数中心节点（Hub），需无越界、无 `NaN`/`-Inf` 泄漏。
- **优化提示**：重点考察 CSR 变长段负载均衡（如 Merge-Path / Warp-per-Row / Hub-Splitting）、无原子冲突的分段累加与通道维向量化访存。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L2-03` · `segmented_scatter_reduce`（CANN 原型名：`SegmentedScatterReduce`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L2`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather;Materials;Fluid` · 潜在服务套件：`MindEarth;MindChemistry;MindFlow` |
| **从哪来（代表论文 / 项目）** | PyTorch Geometric / torch-scatter (Fey & Lenssen, ICLR Workshop 2019) — 不规则变长邻域特征聚合与原子力累加底座 |
| **源模型与关联库 / Issues** | 源模型：`GraphCast, MACE, MeshGraphNets` · 关联库/Issue：`torch-scatter, PyG, PhysicsNeMo` |
| **遴选理由** | 所有科学图网络与粒子力累加公共底座, 区别于CANN Bench定长Reduce |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `torch-scatter, PyG, PhysicsNeMo`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`src` (['float32', 'bfloat16'], shape: `[E, C]`); `row_ptr` (['int32'], shape: `[N + 1]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16'], shape: `[N, C]`)
  * **属性（Attrs）**：`reduce` (default=`sum`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.0005`, `bfloat16: 0.015625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
