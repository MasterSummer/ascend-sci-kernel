# `M4-L3-02`: `outer_product_mean`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenFold (`aqlaboratory/openfold`, `OuterProductMean`)、AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 10)、AlphaFold 3 (Algorithm 9)、Boltz、Protenix

## 数学定义

将多序列比对（MSA）共进化表征沿序列维 $S$ 做带掩码的外积规约、线性投影映射到 2D 残基对（Pair）表征后再除以掩码计数归一化项（严格对齐 OpenFold `OuterProductMean._forward` 中 `linear_out` 先于 `/ norm` 的执行顺序），核心挑战是在不物化 5D 巨型张量 $[B, S, N, N, C_h^2]$ 的前提下完成融合缩并。

给定输入：
- 左右 MSA 投影特征 $a, b \in \mathbb{R}^{B \times S \times N \times C_h}$；
- 二值 MSA 掩码 $m \in \{0, 1\}^{B \times S \times N}$；
- 输出线性层权重 $W_{\text{out}} \in \mathbb{R}^{C_h^2 \times C_z}$ 与偏置 $b_{\text{out}} \in \mathbb{R}^{C_z}$；
- 属性 `eps`：分母稳定项（默认 $10^{-3}$）。

计算公式：
$$\tilde{a}_{b,s,i,p} = m_{b,s,i}\,a_{b,s,i,p},\quad \tilde{b}_{b,s,j,q} = m_{b,s,j}\,b_{b,s,j,q}$$
$$O_{b,i,j,p,q} = \sum_{s=0}^{S-1} \tilde{a}_{b,s,i,p}\,\tilde{b}_{b,s,j,q}$$
将 $(p, q)$ 展平为通道维 $d = p \cdot C_h + q \in [0, C_h^2)$，先做输出线性投影再除以归一化分母：
$$Z_{b,i,j,c} = \frac{\sum_{d=0}^{C_h^2 - 1} O_{b,i,j,d}\, W_{\text{out}, d, c} + b_{\text{out}, c}}{\sum_{s=0}^{S-1} m_{b,s,i}\,m_{b,s,j} + \epsilon}$$

## 契约与优化提示
- 禁止物化 $[B, S, N, N, C_h^2]$ 中间张量；应将 MSA 外积规约直接映射为沿 $S$ 维缩并的矩阵乘（GEMM），或分块融合输出线性投影。
- 必须严格保持 `linear_out`（含 `b_out`）在 `/ (norm + eps)` 之前的 OpenFold 运算顺序；当某残基对 $(i, j)$ 全被掩码时，输出为 $b_{\text{out}} / \epsilon$ 且无 `NaN`。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L3-02` · `outer_product_mean`（CANN 原型名：`OuterProductMean`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | AlphaFold 2 (Jumper et al., Nature 2021, 2024 诺贝尔化学奖) & OpenFold (Nature Methods 2024) — 将 MSA 投影到 2D Pair 残基对表征 |
| **源模型与关联库 / Issues** | 源模型：`AlphaFold2/3, OpenFold, Boltz, Protenix` · 关联库/Issue：`OpenFold, LMI4Boltz, VitaKernels` |
| **遴选理由** | OpenFold与LMI4Boltz明确点名的显存墙, 需融合规约避免物化4D中间张量 |
| **上游源码血统（Pinned SHA）** | 仓库：`aqlaboratory/openfold` · Commit：`be2ec1841f`（完整 SHA `be2ec1841f16c966c65ae0e7599ebbadc725757d`） · 源文件：`openfold/model/outer_product_mean.py` · 符号：`OuterProductMean` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 2.220e-16`） |
| 开源仓库与活跃度 | `aqlaboratory/openfold` · Stars: **3,468★** · 累计 Issue/PR: **593** · 最近提交: `2025-12-16` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **53,333**（年均 10667/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`a` (['float32', 'bfloat16', 'float16'], shape: `[B, S, N, C_h]`); `b` (['float32', 'bfloat16', 'float16'], shape: `[B, S, N, C_h]`); `msa_mask` (['float32', 'bfloat16', 'float16'], shape: `[B, S, N]`); `w_out` (['float32', 'bfloat16', 'float16'], shape: `[C_h*C_h, C_z]`); `b_out` (['float32', 'bfloat16', 'float16'], shape: `[C_z]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, C_z]`)
  * **属性（Attrs）**：`eps` (default=`0.001`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
