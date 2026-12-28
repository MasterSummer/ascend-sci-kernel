# `M4-L4-06`: `bi_directional_ssm_scan_genomics`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P2，昇腾高适配 Batch1）
- **来源模型与代表工作**：Caduceus (*Schiff et al., ICML 2024*, RC-Equivariant BiMamba for Double-Stranded DNA)

## 数学定义

双链 DNA 基因组建模的**反向互补（Reverse-Complement, RC）等变双向选择性状态空间模型（Bi-Directional Selective SSM）扫描算子**：利用共享参数在正向链与反向互补链上并行执行对数深度结合扫描（Parallel Associative Scan），使输出在 DNA 双螺旋反向互补对称群下严格等变。

定义序列-通道反向互补算子 $\mathrm{RC}(X)_{b, t, d} = X_{b, L-1-t, D-1-d}$（对状态矩阵 $B, C$ 仅翻转序列轴 $\mathrm{flip}_L$）。

给定输入：
- 序列输入 $x \in \mathbb{R}^{B \times L \times D}$、步长 logits $\Delta_{\text{raw}} \in \mathbb{R}^{B \times L \times D}$、输出门控 $z \in \mathbb{R}^{B \times L \times D}$；
- 状态转移对数参数 $a_{\log} \in \mathbb{R}^{D \times N}$；
- 输入依赖状态矩阵 $B_{\text{ssm}}, C_{\text{ssm}} \in \mathbb{R}^{B \times L \times N}$；
- 跳跃连接向量 $d_{\text{skip}} \in \mathbb{R}^{D}$；
- 属性 `rc_equivariant`（默认 `True`；为 `True` 时反向分支同时翻转序列轴与通道轴，为 `False` 时仅翻转序列轴）。

计算公式：
1. **单向选择性 SSM 递推** $\mathcal{S}(x, \Delta_{\text{raw}}, B, C)$：
   $$\Delta_t = \mathrm{softplus}(\Delta_{\text{raw}, t}), \quad A = -\exp(a_{\log}) < 0$$
   $$\bar{A}_t = \exp(\Delta_t \odot A) \in (0, 1], \quad \bar{u}_t = (\Delta_t \odot x_t) \otimes B_t$$
   $$h_t = \bar{A}_t \odot h_{t-1} + \bar{u}_t \quad (h_{-1} = 0), \quad y_t = \sum_{n=0}^{N-1} C_{t,n}\, h_{t,n} + d_{\text{skip}} \odot x_t$$
   上述线性一阶递推通过结合算子 $(a_2, u_2) \circ (a_1, u_1) = (a_2 a_1,\, a_2 u_1 + u_2)$ 以 $O(\log_2 L)$ 深度并行前缀扫描精确求解。
2. **RC-等变双向融合与 SiLU 门控**：
   - 当 `rc_equivariant=True`：
     $$y^{\text{fwd}} = \mathcal{S}(x, \Delta_{\text{raw}}, B, C),\quad y^{\text{bwd}} = \mathrm{RC}\bigl(\mathcal{S}(\mathrm{RC}(x), \mathrm{RC}(\Delta_{\text{raw}}), \mathrm{flip}_L(B), \mathrm{flip}_L(C))\bigr)$$
   - 当 `rc_equivariant=False`：将 $\mathrm{RC}$ 替换为仅沿序列轴翻转 $\mathrm{flip}_L$。
   - 最终输出：
     $$\mathrm{out} = \mathrm{SiLU}(z) \odot \frac{y^{\text{fwd}} + y^{\text{bwd}}}{2}$$

## 契约与优化提示
- 当 `rc_equivariant=True` 时，对输入施加反向互补变换 $(x, \Delta_{\text{raw}}, z) \mapsto \mathrm{RC}(\cdot)$ 且 $(B, C) \mapsto \mathrm{flip}_L(\cdot)$，输出严格满足 $\mathrm{out}' = \mathrm{RC}(\mathrm{out})$。
- 与通用单向 Mamba 不同，双向融合需同时管理正反两路状态扫描与片上 `SiLU` 门控融合，避免将 $O(B L D N)$ 隐状态写回 HBM。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L4-06` · `bi_directional_ssm_scan_genomics`（CANN 原型名：`BiDirectionalSsmScanGenomics`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L4`** · 优先级 `P2` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Genomics` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | Caduceus (Schiff et al., ICML 2024) — 引入 DNA 双螺旋反向互补等变性的双向长序列状态空间扫描 |
| **源模型与关联库 / Issues** | 源模型：`Caduceus (RC-Equivariant DNA)` · 关联库/Issue：`Caduceus` |
| **遴选理由** | DNA双螺旋特有的反向互补等变状态空间扫描, 与CANN Bench通用单向Mamba形成差异化 |
| **上游源码血统（Pinned SHA）** | 仓库：`kuleshov-group/caduceus` · Commit：`0060a6d807`（完整 SHA `0060a6d8079b6a040fc55d505e15972a327b70a6`） · 源文件：`caduceus/modeling_rcps.py` · 符号：— · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 开源仓库与活跃度 | `kuleshov-group/caduceus` · Stars: **257★** · 累计 Issue/PR: **81** · 最近提交: `2026-03-18` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **373**（年均 186/年）· 验活分级: **`T3_Niche`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[B, L, D]`); `dt_raw` (['float32', 'bfloat16', 'float16'], shape: `[B, L, D]`); `a_log` (['float32', 'bfloat16', 'float16'], shape: `[D, N]`); `b_ssm` (['float32', 'bfloat16', 'float16'], shape: `[B, L, N]`); `c_ssm` (['float32', 'bfloat16', 'float16'], shape: `[B, L, N]`); `d_skip` (['float32', 'bfloat16', 'float16'], shape: `[D]`); `z` (['float32', 'bfloat16', 'float16'], shape: `[B, L, D]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, L, D]`)
  * **属性（Attrs）**：`rc_equivariant` (default=`True`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
