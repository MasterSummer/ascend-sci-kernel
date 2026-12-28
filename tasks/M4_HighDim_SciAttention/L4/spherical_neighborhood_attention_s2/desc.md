# `M4-L4-07`: `spherical_neighborhood_attention_s2`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`
- **来源模型与代表工作**：`NVIDIA/torch-harmonics`（`torch_harmonics/attention/neighborhood_attention.py` :: `NeighborhoodAttentionS2`、`torch_harmonics/attention/kernels_torch/attention_regular_torch.py` :: `_neighborhood_s2_attention_regular_fwd_torch`、`torch_harmonics/neighborhood.py` :: `precompute_neighborhood_arcs_s2`、`torch_harmonics/quadrature.py` :: `clenshaw_curtiss_weights`，*Bonev et al., 2025*），全球气象与地球系统神经算子球面测地局部注意力核心算子

## 数学定义

与上游 `NVIDIA/torch-harmonics` 规则球面网格测地邻域自注意力（`NeighborhoodAttentionS2` + `_neighborhood_s2_attention_regular_torch`）1:1 对齐的纯 PyTorch 实现。给定规则等角（Clenshaw-Curtis）球面网格上的查询 $Q \in \mathbb{R}^{B \times H \times \text{Lat}_{\text{out}} \times \text{Lon}_{\text{out}} \times D_k}$、键 $K \in \mathbb{R}^{B \times H \times \text{Lat}_{\text{in}} \times \text{Lon}_{\text{in}} \times D_k}$、值 $V \in \mathbb{R}^{B \times H \times \text{Lat}_{\text{in}} \times \text{Lon}_{\text{in}} \times D_v}$（满足 $\text{Lon}_{\text{in}} \bmod \text{Lon}_{\text{out}} = 0$，经度步幅 $p = \text{Lon}_{\text{in}} / \text{Lon}_{\text{out}}$）、输入纬圈球面积分求积权重 $w \in \mathbb{R}^{\text{Lat}_{\text{in}}}$（每点权重 $w_i = \frac{2\pi}{\text{Lon}_{\text{in}}} w_{\theta, i}$）以及折叠经度后的 CSR 测地邻域模板 `(col_idx, row_off)`：

1. **球面测地圆盘邻域定义**（`precompute_neighborhood_arcs_s2(fold_longitude=True)`）：
   对输出纬圈 $h_o$（余纬 $\theta_o$，参考经度 $\phi_o = 0$）与输入纬圈 $h_i$（余纬 $\theta_i$），球面大圆距离满足 $d((\theta_o, 0), (\theta_i, \phi)) \le r = \min((1 + 10^{-3})\theta_{\text{cutoff}}, \pi)$ 的经度区间半角为
   $$
   \cos\Delta_{h_o, h_i} = \frac{\cos r - \cos\theta_o \cos\theta_i}{\sin\theta_o \sin\theta_i}
   $$
   极点（$|\sin\theta_o\sin\theta_i| < 10^{-14}$）或 $\cos\Delta \le -1 + 10^{-12}$ 时覆盖整条纬圈；否则在经度环上做周期卷绕截取连续弧段，展开为 CSR 列索引 $\text{col\_idx}[e] = h_i \cdot \text{Lon}_{\text{in}} + w_{i,\text{ref}}$。
2. **周期经度卷绕收集与球面求积加权 Softmax 注意力**：
   对任意输出格点 $(h_o, w_o)$ 及第 $e \in [\text{row\_off}[h_o], \text{row\_off}[h_o + 1])$ 个邻域点，周期经度平移得输入坐标：
   $$
   h_i = \lfloor \text{col\_idx}[e] / \text{Lon}_{\text{in}} \rfloor, \qquad
   w_i = \bigl((\text{col\_idx}[e] \bmod \text{Lon}_{\text{in}}) + p \cdot w_o\bigr) \bmod \text{Lon}_{\text{in}}
   $$
   记缩放查询 $\tilde{Q} = s \cdot Q$（默认 $s = D_k^{-1/2}$），局部打分 $a_e = \langle \tilde{Q}_{b,h,h_o,w_o},\; K_{b,h,h_i,w_i} \rangle$，球面求积加权归一化注意力输出为：
   $$
   \alpha_e = w_{h_i}\,\exp\!\bigl(a_e - \max_{e'} a_{e'}\bigr), \qquad
   \text{out}_{b,h,h_o,w_o} = \frac{\sum_e \alpha_e\,V_{b,h,h_i,w_i}}{\sum_e \alpha_e}
   $$
   （若某纬圈邻域为空或分母为零，输出置 $0$，与上游 `_reciprocal_or_zero` 一致）。

## 契约与优化提示
- 支持自注意力（$\text{Lat}_{\text{in}} = \text{Lat}_{\text{out}}, \text{Lon}_{\text{in}} = \text{Lon}_{\text{out}}, p=1$）与球面下采样注意力（$\text{Lon}_{\text{in}} = p \cdot \text{Lon}_{\text{out}}$）。
- 按输出纬圈向量化并行处理全部 `(B, H, Lon_out, K_ho)` 邻域点积与加权聚合，无需经度双层循环；最大张量秩 5，无原地写入，支持对 `q`、`k`、`v`、`ring_weights` 的自动微分。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L4-07` · `spherical_neighborhood_attention_s2`（CANN 原型名：`SphericalNeighborhoodAttentionS2`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32/BF16` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather;Astronomy;Fluid` · 潜在服务套件：`MindEarth;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | NVIDIA torch-harmonics (82.7k PyPI/30d, 2025-2026) — 实锤 #377/#430 球面邻域注意力及二阶导缺口 |
| **源模型与关联库 / Issues** | 源模型：`NVIDIA torch-harmonics (NeighborhoodAttentionS2)` · 关联库/Issue：`NVIDIA/torch-harmonics#377, #430` |
| **遴选理由** | 比 DISCO 更新一代的球面注意力算子，直击 torch-harmonics#377/#430 二阶导与非 CUDA 路径缺失 |
| **上游源码血统（Pinned SHA）** | 仓库：`NVIDIA/torch-harmonics` · Commit：`4a1c0165b8`（完整 SHA `4a1c0165b8ea47bf6249306df32ff4cdfbd5e254`） · 源文件：`torch_harmonics/attention/attention.py` · 符号：`NeighborhoodAttentionS2, _neighborhood_s2_attention_regular_fwd_torch, precompute_neighborhood_arcs_s2, clenshaw_curtiss_weights` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.110e-15`） |
| 开源仓库与活跃度 | `NVIDIA/torch-harmonics` · Stars: **737★** · 累计 Issue/PR: **472** · 最近提交: `2026-12-16` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **82,651** · OpenAlex 实测引用: **527**（年均 176/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`q` (['float32', 'bfloat16', 'float16'], shape: `[B, H, Lat_out, Lon_out, D_k]`); `k` (['float32', 'bfloat16', 'float16'], shape: `[B, H, Lat_in, Lon_in, D_k]`); `v` (['float32', 'bfloat16', 'float16'], shape: `[B, H, Lat_in, Lon_in, D_v]`); `ring_weights` (['float32', 'bfloat16', 'float16'], shape: `[Lat_in]`); `col_idx` (['int64'], shape: `[NNZ]`); `row_off` (['int64'], shape: `[Lat_out + 1]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, H, Lat_out, Lon_out, D_v]`)
  * **属性（Attrs）**：`scale` (default=`0.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
