# `M5-L4-03`: `chunked_gno_integral_transform`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L4`
- **来源模型与代表工作**：`neuraloperator/neuraloperator` (*Li et al., NeurIPS 2023 GINO / GNO*; commit `a6648eeeb60fe0837f2d7d021517a945a159a0c8`, issues `#726` / `#740`)

## 数学定义

在图神经算子（Graph Neural Operator, GNO / GINO）中，给定源网格点坐标 $y \in \mathbb{R}^{N \times d_y}$、目标查询点坐标 $x \in \mathbb{R}^{M \times d_x}$、源网格输入函数 $f_y \in \mathbb{R}^{N \times C_{\text{in}}}$、CSR 格式邻域图 $(\text{neighbors\_index} \in \mathbb{Z}^{E}, \text{neighbors\_row\_splits} \in \mathbb{Z}^{M+1})$、可选边求积权重 $w \in \mathbb{R}^{E}$ 以及参数化核函数 $\kappa_\theta$ 的两层通道 MLP（$W_1, b_1, W_2, b_2$，激活函数 GELU），计算分块流式核积分变换（与 `neuralop/layers/integral_transform.py` `IntegralTransform.forward` 逐行数学等价，同时通过按边分块 `chunk_size` 避免 $O(E \cdot H)$ 显存 OOM）：

对目标节点 $i \in \{0, \dots, M-1\}$ 的 CSR 邻域边集合 $\mathcal{E}(i) = [\text{splits}[i],\, \text{splits}[i+1])$ 及每条边 $e \in \mathcal{E}(i)$ 对应的源点 $j = \text{neighbors\_index}[e]$：

1. **边特征拼接**：
   - `linear` / `linear_kernelonly`：$z_e = [y_j,\, x_i] \in \mathbb{R}^{d_y + d_x}$
   - `nonlinear` / `nonlinear_kernelonly`：$z_e = [y_j,\, x_i,\, f_y[j]] \in \mathbb{R}^{d_y + d_x + C_{\text{in}}}$
2. **两层 GELU 通道 MLP 核评估**：
   $$\kappa_e = W_2\,\operatorname{GELU}(W_1 z_e + b_1) + b_2 \in \mathbb{R}^{C_{\text{out}}}$$
3. **函数调制与求积加权**：
   $$m_e = \begin{cases}\kappa_e \odot f_y[j], & \text{transform\_type} \in \{\text{linear}, \text{nonlinear}\}, \\ \kappa_e, & \text{transform\_type} \in \{\text{linear\_kernelonly}, \text{nonlinear\_kernelonly}\}.\end{cases}$$
   若 `use_weights = True`，执行 $m_e \leftarrow m_e \cdot w_e$ 并强制归约为求和（与上游 `integral_transform.py` 第 213 行一致）。
4. **CSR 分段归约（按边分块流式累加）**：
   $$\text{out}[i] = \frac{1}{s_i}\sum_{e \in \mathcal{E}(i)} m_e, \qquad s_i = \begin{cases}\max(|\mathcal{E}(i)|, 1), & \text{reduction} = \text{mean} \land \neg\text{use\_weights}, \\ 1, & \text{otherwise.}\end{cases}$$
   空邻域节点（$|\mathcal{E}(i)| = 0$）输出严格为 $\mathbf{0}$。

## 契约与物理性质
- **分块无关性**：输出严格独立于 `chunk_size` 取值（在 FP64 下与全量 `IntegralTransform.forward` 误差 $< 10^{-13}$）。
- **四类 GNO 核变换全覆盖**：完整支持 `linear`、`linear_kernelonly`、`nonlinear`、`nonlinear_kernelonly` 以及有/无求积权重与 `sum`/`mean` 归约。
- **硬件优化提示**：在 NPU/GPU 上可将边 gather + 2-layer GEMM/GELU + CSR segment reduce 融合为边分块流水线微核，消除海量边中间张量 `[E, H]` 的 HBM 落盘（对应 `neuraloperator#726` / `#740`）。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L4-03` · `chunked_gno_integral_transform`（CANN 原型名：`ChunkedGnoIntegralTransform`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/BF16` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;SolidMechanics;GeneralPDE` · 潜在服务套件：`MindFlow;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | GINO (Li et al., NeurIPS 2023) & neuraloperator#726/#740 (10.1k PyPI/30d) — 实锤 GNO 分块核积分 OOM 痛点 |
| **源模型与关联库 / Issues** | 源模型：`GINO / GNO (neuraloperator)` · 关联库/Issue：`neuraloperator/neuraloperator#726, #740, #337` |
| **遴选理由** | 直击 neuraloperator#726/#740/#337 真实 OOM/极慢 Issue，类 FlashAttention 分块消除千万邻域边显存墙 |
| **上游源码血统（Pinned SHA）** | 仓库：`neuraloperator/neuraloperator` · Commit：`a6648eeeb6`（完整 SHA `a6648eeeb60fe0837f2d7d021517a945a159a0c8`） · 源文件：`neuralop/layers/integral_transform.py; neuralop/layers/gno_block.py` · 符号：`IntegralTransform.forward` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.776e-15`） |
| 开源仓库与活跃度 | `neuraloperator/neuraloperator` · Stars: **4,047★** · 累计 Issue/PR: **774** · 最近提交: `2026-10-17` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **10,081** · OpenAlex 实测引用: **7,534**（年均 1507/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`y` (['float32'], shape: `[N, d_y]`); `x` (['float32'], shape: `[M, d_x]`); `f_y` (['float32'], shape: `[N, C_in]`); `neighbors_index` (['int64'], shape: `[E]`); `neighbors_row_splits` (['int64'], shape: `[M + 1]`); `edge_weights` (['float32'], shape: `[E]`); `w1` (['float32'], shape: `[H, d_mlp_in]`); `b1` (['float32'], shape: `[H]`); `w2` (['float32'], shape: `[C_out, H]`); `b2` (['float32'], shape: `[C_out]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[M, C_out]`)
  * **属性（Attrs）**：`transform_type` (default=`linear`); `reduction` (default=`sum`); `use_weights` (default=`False`); `chunk_size` (default=`4096`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
