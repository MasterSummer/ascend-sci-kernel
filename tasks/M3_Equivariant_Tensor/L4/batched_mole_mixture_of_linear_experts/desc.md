# `M3-L4-05`: `batched_mole_mixture_of_linear_experts`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（v1.1 源码落地）
- **来源模型与代表工作**：`facebookresearch/fairchem` (`UMA` — Universal Models for Atoms, `MOLE.forward` / `MOLEDGL.forward`, `fairchem#2305`, *Wood et al., Meta FAIR Chemistry 2025*)

## 数学定义

严格遵循 **`facebookresearch/fairchem`** (`packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py`: `MOLE.forward`, `MOLEDGL.forward`, `_softmax`, `_pnorm`) 实现通用原子势模型 **UMA** 的核心条件路由层——**变长批量线性专家混合（Batched Mixture of Linear Experts, MoLE）**。

与传统逐 token 稀疏路由 MoE 不同，MoLE 在系统（分子/晶体构型）粒度合并 $E$ 个线性专家权重，随后对属于各变长系统的原子特征执行分组矩阵乘（Segmented GEMM）：

1. **可选系统级路由系数归一化**（`routing_norm`）：
   - `"none"`：直接使用输入系数 $\tilde{\alpha} = \alpha \in \mathbb{R}^{B_{\text{sys}} \times E}$；
   - `"softmax"`（`mole._softmax`）：$\tilde{\alpha}_{s, e} = \operatorname{softmax}_e(\alpha_{s, :}) + 0.005$；
   - `"pnorm"`（`mole._pnorm`）：$\tilde{\alpha}_{s, :} = \dfrac{|\alpha_{s, :}| + 2 / B_{\text{sys}}}{\||\alpha_{s, :}| + 2 / B_{\text{sys}}\|_1}$。
2. **系统专属线性权重合并**：
   $$
   W^{(s)}_{o, i} = \sum_{e=0}^{E-1} \tilde{\alpha}_{s, e}\, W_{e, o, i}, \qquad s \in \{0, \dots, B_{\text{sys}}-1\}
   $$
   对应 `torch.einsum("eoi,be->boi", weights, coeffs)`，形状 $[B_{\text{sys}}, C_{\text{out}}, C_{\text{in}}]$。
3. **变长批量原子特征线性投影**：
   对每个原子 $n \in \{0, \dots, N_{\text{total}}-1\}$ 及其所属系统索引 $s = \text{batch\_idx}[n]$：
   $$
   y_{n, o} = \sum_{i=0}^{C_{\text{in}}-1} x_{n, i}\, W^{(s)}_{o, i} + \mathbb{I}[\text{use\_bias}]\, b_o
   $$
   当 `batch_idx` 按系统连续排列时，等价于 `MOLEDGL` 中的 `segment_mm(x, W, mole_sizes)`；同时支持任意乱序 `batch_idx`。

## 契约与优化提示
- 要求 `x.shape == [N_total, C_in]`、`weights.shape == [E, C_out, C_in]`、`alpha.shape == [B_sys, E]`、`batch_idx.shape == [N_total]`（取值 $0 \le \text{batch\_idx}[n] < B_{\text{sys}}$）、`bias.shape == [C_out]`。
- 在昇腾/GPU 上，`MOLE.forward` 的原生 Python 分段循环在小系统高 batch 场景（`fairchem#2305`）下受限于高频 kernel launch 开销；融合实现可采用 Grouped GEMM / `segment_mm` 将全部变长系统的权重合并与矩阵乘打包至单次设备调度。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L4-05` · `batched_mole_mixture_of_linear_experts`（CANN 原型名：`BatchedMoleMixtureOfLinearExperts`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Launch_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry;MD` · 潜在服务套件：`MindChemistry;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | Meta FAIRChem UMA (2025, 65.3k PyPI/30d, 2.4k★) — 实锤 fairchem#2305 Launch-bound 瓶颈 |
| **源模型与关联库 / Issues** | 源模型：`Meta FAIRChem UMA (Universal Models for Atoms, 2025)` · 关联库/Issue：`facebookresearch/fairchem#2305` |
| **遴选理由** | 直击 fairchem#2305 真实 Issue（Python 逐体系循环导致 A100 比 RTX A2000 还慢），Grouped GEMM 融合提速显著 |
| **上游源码血统（Pinned SHA）** | 仓库：`facebookresearch/fairchem` · Commit：`881a9a24c3`（完整 SHA `881a9a24c3c295fbe066d081055a9e3b43d88cc4`） · 源文件：`packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py` · 符号：`MOLE.forward / MOLEDGL.forward / _softmax / _pnorm` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `facebookresearch/fairchem` · Stars: **2,406★** · 累计 Issue/PR: **2,468** · 最近提交: `2026-12-23` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **65,303** · OpenAlex 实测引用: **577**（年均 288/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[N_total, C_in]`); `weights` (['float32', 'bfloat16', 'float16'], shape: `[E, C_out, C_in]`); `alpha` (['float32', 'bfloat16', 'float16'], shape: `[B_sys, E]`); `batch_idx` (['int64'], shape: `[N_total]`); `bias` (['float32', 'bfloat16', 'float16'], shape: `[C_out]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[N_total, C_out]`)
  * **属性（Attrs）**：`use_bias` (default=`True`); `routing_norm` (default=`none`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
