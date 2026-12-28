# `M3-L3-02`: `irreps_layout_transpose_linear`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`e3nn/e3nn` (`e3nn.o3.Linear`)、NVIDIA cuEquivariance (*2024–2025*)、MACE (*NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)

## 数学定义

在 3D 等变图网络（MACE / NequIP）中，常规 `e3nn` 将不可约表示（irreps）按 **`mul_ir`** 内存布局存储：对每个角动量阶数 $l \in \{0, \dots, L_{\max}\}$，块形状为 $[N, C_{\text{in}}, 2l+1]$ 并展平拼接为 $[N, C_{\text{in}} (L_{\max}+1)^2]$；而硬件友好的 **`ir_mul`** 布局（NVIDIA cuEquivariance）将通道维置于最内层，每阶块形状为 $[N, 2l+1, C_{\text{out}}]$ 并拼接为 $[N, (L_{\max}+1)^2 C_{\text{out}}]$，以实现合并访存与 Cube/Tensor Core 矩阵乘加速。

本算子将 **irreps 内存布局重排（`mul_ir` $\leftrightarrow$ `ir_mul`）** 与 **`e3nn.o3.Linear` 等变线性通道混合层** 融合为单 Pass 计算：

1. **按 Schur 引理与 `e3nn` 路径归一化（`path_normalization="element"`）的等变线性映射**：不同角动量阶数 $l$ 之间不混合，同一阶数 $l$ 下所有磁量子数 $m \in \{-l, \dots, +l\}$ 共享通道权重矩阵 $W^{(l)} \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$ 并乘以 `e3nn.o3.Linear` 精确路径方差归一化因子 $\alpha^{-1/2} = C_{\text{in}}^{-1/2}$；标量偏置 $b \in \mathbb{R}^{C_{\text{out}}}$（路径权重 $1.0$）仅作用于 $l = 0$ 分量以严格保持 $O(3)$ 等变性：
   $$
   Y^{(l)}_{n, m, o} = \frac{1}{\sqrt{C_{\text{in}}}}\sum_{i=0}^{C_{\text{in}}-1} X^{(l)}_{n, i, m} \, W^{(l)}_{i, o} + \delta_{l, 0} \, b_o, \qquad l = 0, \dots, L_{\max},\; m \in [-l, l]
   $$

2. **双向布局转换模式**（`layout_mode`）：
   - `"mul_ir_to_ir_mul"`：输入 `x [N, C_in * (L_max + 1)^2]` 为按 $l$ 拼接的 `[N, C_in, 2l+1]`；输出 `out [N, (L_max + 1)^2 * C_out]` 为按 $l$ 拼接的 `[N, 2l+1, C_out]`。
   - `"ir_mul_to_mul_ir"`：输入 `x [N, (L_max + 1)^2 * C_in]` 为按 $l$ 拼接的 `[N, 2l+1, C_in]`；输出 `out [N, C_out * (L_max + 1)^2]` 为按 $l$ 拼接的 `[N, C_out, 2l+1]`。

## 契约与优化提示
- 设 $D = (L_{\max} + 1)^2$，要求 `x.shape == [N, C_in * D]`、`weight.shape == [lmax + 1, C_in, C_out]`、`bias_l0.shape == [C_out]`。
- 严格满足 $SO(3)$ 等变性：$f(D(R) X) = D(R) f(X)$，且当 $W^{(l)} = \sqrt{C_{\text{in}}}\, I, b = 0$ 时两种模式互为严格逆变换。
- 融合实现可在读入片上分块时完成转置并直接送入 Cube GEMM，避免独立布局转置 Kernel 带来的整张量 HBM 额外读写。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L3-02` · `irreps_layout_transpose_linear`（CANN 原型名：`IrrepsLayoutTransposeLinear`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry` · 潜在服务套件：`MindChemistry` |
| **从哪来（代表论文 / 项目）** | NVIDIA cuEquivariance (2024–2025) — 改变不可约表示内存排布(ir_mul)以释放 GPU 合并访存带宽 |
| **源模型与关联库 / Issues** | 源模型：`MACE, NequIP` · 关联库/Issue：`cuEquivariance` |
| **遴选理由** | e3nn默认布局访存不合并, cuEquivariance专设布局转换+线性融合以释放带宽 |
| **上游源码血统（Pinned SHA）** | 仓库：`e3nn/e3nn` · Commit：`2aa7f58440`（完整 SHA `2aa7f58440a06b15352a2cbce01fa4c26f824969`） · 源文件：`e3nn/o3/_linear.py` · 符号：`Linear / _codegen_linear` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.332e-15`） |
| 开源仓库与活跃度 | `e3nn/e3nn` · Stars: **1,295★** · 累计 Issue/PR: **543** · 最近提交: `2026-02-13` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **651,574** · OpenAlex 实测引用: **703**（年均 176/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[N, C_in * (lmax + 1)^2]`); `weight` (['float32', 'bfloat16', 'float16'], shape: `[lmax + 1, C_in, C_out]`); `bias_l0` (['float32', 'bfloat16', 'float16'], shape: `[C_out]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[N, C_out * (lmax + 1)^2]`)
  * **属性（Attrs）**：`lmax` (default=`3`); `layout_mode` (default=`mul_ir_to_ir_mul`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
