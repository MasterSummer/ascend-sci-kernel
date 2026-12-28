# `M4-L3-03`: `msa_pair_weighted_averaging`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 3 (*Abramson et al., Nature 2024*, Algorithm 10)、Boltz-1/2、Protenix

## 数学定义

AlphaFold 3 用以替代旧版昂贵 MSA 行自注意力的精简核心模块：注意力权重**仅由 2D 残基对表征（Pair Representation）决定**，跨全部 $S$ 条 MSA 序列共享同一权重矩阵对值张量做加权聚合，并施加 Sigmoid 输出门控。

给定输入：
- MSA 值张量 $V \in \mathbb{R}^{B \times S \times N \times H \times D}$；
- MSA 输出门控张量 $G \in \mathbb{R}^{B \times S \times N \times H \times D}$；
- 2D 对偏置 logits $B_{\text{pair}} \in \mathbb{R}^{B \times H \times N \times N}$；
- 二值残基有效掩码 $m \in \{0, 1\}^{B \times N}$。

计算公式：
$$W_{b,h,i,j} = \begin{cases} \mathrm{softmax}_j\bigl(B_{\text{pair}, b,h,i,j} + M_{b,j}\bigr), & \sum_k m_{b,k} > 0 \\ 0, & \text{otherwise} \end{cases}, \quad M_{b,j} = \begin{cases} 0, & m_{b,j} \ge 0.5 \\ -\infty, & m_{b,j} < 0.5 \end{cases}$$
$$O_{b,s,i,h,d} = m_{b,i} \cdot \sigma(G_{b,s,i,h,d}) \cdot \sum_{j=0}^{N-1} W_{b,h,i,j}\, V_{b,s,j,h,d}$$

## 契约与优化提示
- 权重 $W \in \mathbb{R}^{B \times H \times N \times N}$ 与 MSA 深度 $S$ 无关，可将 `W` 驻留片上复用以在单次矩阵乘中完成所有 $S$ 条序列的加权聚合。
- 全掩码样本必须安全输出全零且无 `NaN`。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L3-03` · `msa_pair_weighted_averaging`（CANN 原型名：`MsaPairWeightedAveraging`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | AlphaFold 3 (Nature 2024) & Protenix (ByteDance Seed, 2025) — 替代 AF2 昂贵 MSA 行注意力的精简核心模块 |
| **源模型与关联库 / Issues** | 源模型：`AlphaFold3, Boltz, Protenix` · 关联库/Issue：`Protenix, Boltz, VitaKernels` |
| **遴选理由** | AF3取代旧版MSA Row Attention的新主力模块, 融合可显著降低HBM读写 |
| **上游源码血统（Pinned SHA）** | 仓库：`jwohlwend/boltz` · Commit：`b1ebfc46ec`（完整 SHA `b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc`） · 源文件：`src/boltz/model/layers/pairformer.py` · 符号：— · 协议：`MIT` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 开源仓库与活跃度 | `jwohlwend/boltz` · Stars: **4,401★** · 累计 Issue/PR: **780** · 最近提交: `2026-05-29` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **31,526** · OpenAlex 实测引用: **21,409**（年均 10704/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`v` (['float32', 'bfloat16', 'float16'], shape: `[B, S, N, H, D]`); `gate` (['float32', 'bfloat16', 'float16'], shape: `[B, S, N, H, D]`); `pair_bias` (['float32', 'bfloat16', 'float16'], shape: `[B, H, N, N]`); `mask` (['float32', 'bfloat16', 'float16'], shape: `[B, N]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, S, N, H, D]`)
  * **属性（Attrs）**：无
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
