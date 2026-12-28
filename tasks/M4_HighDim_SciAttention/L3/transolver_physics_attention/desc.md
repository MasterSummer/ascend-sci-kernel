# `M4-L3-05`: `transolver_physics_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Transolver (`thuml/Transolver`, `Physics_Attention_Irregular_Mesh`, *Wu et al., ICML 2024*)、Transolver++、NVIDIA PhysicsNeMo

## 数学定义

针对百万级非规则 CFD/PDE 网格的**物理切片注意力（Physics-Attention）**，严格对齐 `thuml/Transolver` `Physics_Attention_Irregular_Mesh`（含跨头共享的 `to_q/to_k/to_v` 线性投影）：将 $N$ 个空间网格点软投影到 $G$ 个隐式物理状态切片（Physics Slices，$G \ll N$），在 $G$ 个物理状态 Token 上执行多头自注意力，再反切片（Deslice）广播回全部 $N$ 个网格点，复杂度由 $O(N^2)$ 降至 $O(N G + G^2)$，且严格满足非结构化网格的**点置换等变性**。

给定输入：
- 网格点多头特征 $X \in \mathbb{R}^{B \times N \times H \times D}$；
- 物理切片分配 logits $S \in \mathbb{R}^{B \times N \times H \times G}$；
- 跨头共享物理 Token 注意力投影权重 $W_Q, W_K, W_V \in \mathbb{R}^{D \times D}$（对应 `nn.Linear(dim_head, dim_head, bias=False)`）；
- 属性：切片 Softmax 温度 $\tau > 0$（默认 `0.5`）、归一化稳定项 $\epsilon > 0$（默认 `1e-5`）。

计算流程：
1. **软物理切片权重**：
   $$W_{b,h,n,g} = \mathrm{softmax}_g\!\left(\frac{S_{b,n,h,g}}{\tau}\right)$$
2. **网格到物理状态聚合（Slice）**：
   $$Z_{b,h,g,d} = \frac{\sum_{n=0}^{N-1} W_{b,h,n,g}\, X_{b,n,h,d}}{\sum_{n=0}^{N-1} W_{b,h,n,g} + \epsilon}$$
3. **物理状态 Token 多头自注意力**：
   $$Q_{b,h} = Z_{b,h} W_Q,\quad K_{b,h} = Z_{b,h} W_K,\quad V_{b,h} = Z_{b,h} W_V$$
   $$\hat{Z}_{b,h} = \mathrm{softmax}\!\left(Q_{b,h} K_{b,h}^T \cdot D^{-1/2}\right) V_{b,h}$$
4. **反切片回投网格（Deslice）**：
   $$Y_{b,n,h,d} = \sum_{g=0}^{G-1} W_{b,h,n,g}\, \hat{Z}_{b,h,g,d}$$

## 契约与优化提示
- 对网格点维 $N$ 施加任意置换 $\pi$（同时置换 $X$ 与 $S$），输出 $Y$ 严格按 $\pi$ 等变。
- Slice 权重 $W \in \mathbb{R}^{B \times H \times N \times G}$ 同时用于 Slice 规约与 Deslice 广播，片上融合 Slice-Attention-Deslice 可消除 $W$ 的二次 HBM 读写。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L3-05` · `transolver_physics_attention`（CANN 原型名：`TransolverPhysicsAttention`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;SolidMechanics;GeneralPDE` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | Transolver (Wu et al., ICML 2024) — 物理切片注意力突破百万级非规则网格 Transformer 算力瓶颈 |
| **源模型与关联库 / Issues** | 源模型：`Transolver, Transolver++` · 关联库/Issue：`PhysicsNeMo, Transolver` |
| **遴选理由** | 当前工业CFD/汽车气动仿真最火PDE架构, 融合Slice-Attn-Deslice收益极大且极适配昇腾 |
| **上游源码血统（Pinned SHA）** | 仓库：`thuml/Transolver` · Commit：`75e0f67643`（完整 SHA `75e0f67643806a81cd1d3f6adc88dd8c02416fe7`） · 源文件：`Physics_Attention.py` · 符号：`Physics_Attention_Irregular_Mesh` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `thuml/Transolver` · Stars: **449★** · 累计 Issue/PR: **28** · 最近提交: `2026-02-26` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **669**（年均 334/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[B, N, H, D]`); `slice_logits` (['float32', 'bfloat16', 'float16'], shape: `[B, N, H, G]`); `w_q` (['float32', 'bfloat16', 'float16'], shape: `[D, D]`); `w_k` (['float32', 'bfloat16', 'float16'], shape: `[D, D]`); `w_v` (['float32', 'bfloat16', 'float16'], shape: `[D, D]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, N, H, D]`)
  * **属性（Attrs）**：`temperature` (default=`0.5`); `eps` (default=`1e-05`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
