# `M3-L4-03`: `mace_symmetric_contraction`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：`ACEsuit/mace` (`SymmetricContraction` / `Contraction`, *Batatia et al., NeurIPS 2022*)、MACE-MP-0、MACE-POLAR、NVIDIA cuEquivariance

## 数学定义

严格遵循 **`ACEsuit/mace`** (`mace/modules/symmetric_contraction.py`: `SymmetricContraction` / `Contraction`, Eq. 10–11) 与 `e3nn.o3.wigner_3j` 广义 Clebsch-Gordan 约定，实现通用原子势 MACE 的核心多体等变层——**高阶对称张量缩并（Higher-Order Body-Order Symmetric Tensor Contraction，$\nu = 1, \dots, \nu_{\max}$）**。

给定节点原子基 $A \in \mathbb{R}^{N \times D_{\text{in}} \times C}$（$D_{\text{in}} = (L_{\max}+1)^2$，采用 `e3nn` 实球谐基）、原子元素索引 $z \in \{0, \dots, S-1\}^N$ 与元素专属权重 $W \in \mathbb{R}^{S \times P_{\text{total}} \times C}$：

1. **广义对称 Clebsch-Gordan 张量基 $U^{(L, \nu)}$**：
   基于 `e3nn` 实 Clebsch-Gordan 系数 $C^{(l_1, l_2, l_3)} = \sqrt{2l_3+1}\,\mathrm{wigner\_3j}(l_1, l_2, l_3)$，对每个输出阶数 $L \in \{0, \dots, L_{\text{out}}\}$（宇称 $(-1)^L$）和体阶 $\nu \in \{1, \dots, \nu_{\max}\}$：
   - 枚举所有满足总 $O(3)$ 宇称守恒 $(l_1 + \dots + l_\nu + L) \equiv 0 \pmod 2$ 的有序角动量组合 $l_1 \le \dots \le l_\nu$（含 $\nu=3$ 时允许的奇宇称中间态如 $1o \otimes 2e \to 2o$ 再与 $2e$ 耦合至 $1o$）；
   - 对 $\nu$ 个输入指标执行全对称化（$S_\nu$ 置换平均）并在同组内做 Gram-Schmidt 正交去重（消除线性相关对称张量），归一化使每个 $m$ 切片具有单位 Frobenius 范数（$\|U^{(L,\nu)}_k\|_F = \sqrt{2L+1}$）。
2. **MACE `Contraction` 多项式缩并（Horner 递归等价形式）**：
   $$
   B^{(L)}_{n, m, c} = \sum_{\nu=1}^{\nu_{\max}} \sum_{k=1}^{P_{L, \nu}} W^{(L, \nu)}_{z_n, k, c}
   \sum_{i_1, \dots, i_\nu} U^{(L, \nu)}_{m, i_1, \dots, i_\nu, k} \prod_{r=1}^{\nu} A_{n, i_r, c}
   $$
   在 `ACEsuit/mace` 中通过从 $\nu = \nu_{\max}$ 降至 $1$ 的 Horner 递归缩并实现；利用 $A^{\otimes \nu}$ 的天然全对称性，亦可通过共享二阶中间张量 $P^{(l_1, l_2 \to l_{12})}$ 与精确正交基系数展开实现代数 1:1 等价的稀疏高效计算。

## 契约与优化提示
- 支持 $1 \le L_{\max} \le 3$、$0 \le L_{\text{out}} \le L_{\max}$、`correlation` $\in \{2, 3\}$；权重按 $\nu=1, 2, (\text{及 }3)$ 依次跨 $L=0 \dots L_{\text{out}}$ 紧凑拼接，总路径数 $P_{\text{total}}$ 由 `(lmax, lmax_out, correlation)` 唯一确定。
- 严格满足 `e3nn` $SO(3)$ 旋转等变性、$O(3)$ 宇称反演等变性及多体齐次标度律（仅启用 $\nu=k$ 权重时 $A \mapsto \lambda A$ 使输出缩放 $\lambda^k$）。
- 通过复用二阶中间张量 $P^{(l_1, l_2 \to l_{12})}$ 与片上元素权重索引融合，可避免显式构造 $O(D_{\text{in}}^3)$ 巨型中间张量。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L4-03` · `mace_symmetric_contraction`（CANN 原型名：`MaceSymmetricContraction`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry` · 潜在服务套件：`MindChemistry` |
| **从哪来（代表论文 / 项目）** | MACE (Batatia et al., NeurIPS 2022) — 通过高阶对称张量缩并仅用两层消息传递即可达到超高力场精度 |
| **源模型与关联库 / Issues** | 源模型：`MACE, MACE-MP-0, MACE-POLAR` · 关联库/Issue：`cuEquivariance, ACEsuit/mace#1474` |
| **遴选理由** | 最流行通用力场MACE的核心层, 原生einsum极慢且cuEq迁移痛点多 |
| **上游源码血统（Pinned SHA）** | 仓库：`ACEsuit/mace` · Commit：`79e484ac46`（完整 SHA `79e484ac46e3de5d061caa8be4de885456b41787`） · 源文件：`mace/modules/symmetric_contraction.py` · 符号：`SymmetricContraction / Contraction` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 8.882e-15`） |
| 开源仓库与活跃度 | `ACEsuit/mace` · Stars: **1,470★** · 累计 Issue/PR: **1,945** · 最近提交: `2026-12-24` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **175,207** · OpenAlex 实测引用: **2,095**（年均 524/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`node_feats` (['float32', 'bfloat16', 'float16'], shape: `[N, (lmax + 1)^2, C]`); `species_idx` (['int64'], shape: `[N]`); `weights` (['float32', 'bfloat16', 'float16'], shape: `[S, P_total, C]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[N, (lmax_out + 1)^2, C]`)
  * **属性（Attrs）**：`lmax` (default=`2`); `lmax_out` (default=`2`); `correlation` (default=`3`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
