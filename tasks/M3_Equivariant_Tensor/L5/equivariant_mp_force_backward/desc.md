# `M3-L5-01`: `equivariant_mp_force_backward`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L5`（P0，昇腾挑战 Batch2，二阶可微）
- **来源模型与代表工作**：MACE (*Batatia et al., NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)、Meta FAIRChem UMA (*2025*)

## 数学定义

实现机器学习原子间势（MLIP）与分子动力学模拟的端到端核心算子——**$O(3)$ 等变消息传递前向势能预测 + 保守原子力 $\mathbf{F} = -\nabla_{\mathbf{r}} E$ + 周期性位力应力张量（Virial Stress）联合反向计算**。

给定 $N$ 个原子的三维笛卡尔坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、初始不变原子特征 $h \in \mathbb{R}^{N \times C}$、有向邻域边索引 `src_idx`/`dst_idx` $\in \{0, \dots, N-1\}^E$、周期性晶格偏移 $\mathbf{S} \in \mathbb{R}^{E \times 3}$、径向 Bessel 频率 $b \in \mathbb{R}^{K}$、径向-角动量映射权重 $W^{\text{rad}} \in \mathbb{R}^{K \times (L+1) \times C}$、多体不变量权重 $W^{\text{inv}} \in \mathbb{R}^{(L+2) \times C}$ 及能量读出权重 $W^{\text{read}} \in \mathbb{R}^{C}$：

1. **边几何与径向/角向编码**（融合 `M3-L1-01` + `M3-L2-01`）：
   $$
   \mathbf{r}_e = \mathbf{r}_{\text{dst}[e]} - \mathbf{r}_{\text{src}[e]} + \mathbf{S}_e, \qquad r_e = \|\mathbf{r}_e\|_2,
   \qquad \phi_{e, k} = \sqrt{\frac{2}{r_c}} \, b_k \operatorname{sinc}\!\left(\frac{b_k r_e}{\pi}\right) f_{\text{env}}(r_e; r_c, p)
   $$
   并计算无极点实球谐基 $Y_e = Y(\hat{\mathbf{r}}_e) \in \mathbb{R}^{E \times (L+1)^2}$（`integral` 归一化）。

2. **等变消息传递与节点聚合**（构造 MACE 原子基 $A_i$）：
   $$
   w_{e, l, c} = \sum_{k=0}^{K-1} \phi_{e, k} \, W^{\text{rad}}_{k, l, c},
   \qquad
   A^{(l)}_{i, m, c} = \sum_{e:\, \text{dst}[e] = i} w_{e, l, c} \, h_{\text{src}[e], c} \, Y_l^m(\hat{\mathbf{r}}_e)
   $$

3. **$O(3)$ 不变多体能量读出**（含二阶模方不变量与 $L \ge 2$ 时的三阶 $(1,1,2)\to 0$ 精确 Clebsch-Gordan 标量缩并）：
   $$
   s^{(1)}_{i, c} = A^{(0)}_{i, 0, c}, \qquad
   s^{(2)}_{i, l, c} = \sum_{m=-l}^{l} \left(A^{(l)}_{i, m, c}\right)^2, \qquad
   s^{(3)}_{i, c} = \mathbb{I}(L \ge 2) \sum_{m_1, m_2, m_3} C^{(1, 1, 2)}_{m_1, m_2, m_3} \, A^{(1)}_{i, m_1, c} \, A^{(1)}_{i, m_2, c} \, A^{(2)}_{i, m_3, c}
   $$
   $$
   E_i = \sum_{c=0}^{C-1} W^{\text{read}}_c \operatorname{SiLU}\!\left(h_{i, c} + s^{(1)}_{i, c} + \sum_{l=0}^{L} W^{\text{inv}}_{l, c} \, s^{(2)}_{i, l, c} + W^{\text{inv}}_{L+1, c} \, s^{(3)}_{i, c}\right),
   \qquad E = \sum_{i=0}^{N-1} E_i
   $$

4. **保守原子力与位力应力张量**：令边力贡献 $\mathbf{f}_e = \frac{\partial E}{\partial \mathbf{r}_e} \in \mathbb{R}^{E \times 3}$，则：
   $$
   \mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i} = -\sum_{e:\, \text{dst}[e]=i} \mathbf{f}_e + \sum_{e:\, \text{src}[e]=i} \mathbf{f}_e,
   \qquad
   W_{\alpha\beta} = \left.\frac{\partial E}{\partial \varepsilon_{\alpha\beta}}\right|_{\varepsilon=0} = \sum_{e=0}^{E-1} f_{e, \alpha} \, r_{e, \beta}
   $$

## 契约与优化提示
- 严格满足全部基础物理守恒律与对称性：
  - 保守力精确等于负能量梯度 $\mathbf{F} = -\nabla_{\mathbf{r}} E$；
  - 平移不变性与牛顿第三定律 $\sum_i \mathbf{F}_i = \mathbf{0}$；
  - 全局 $SO(3)$ 旋转下能量不变 $E(R\mathbf{r}) = E(\mathbf{r})$、力等变 $\mathbf{F}(R\mathbf{r}) = R\mathbf{F}(\mathbf{r})$、位力应力张量对称 $W = W^T$ 且等变 $W(R\mathbf{r}) = R W(\mathbf{r}) R^T$。
- 需支持力/应力损失对模型权重（`w_radial`、`w_inv`、`w_readout`）的二阶自动微分训练，以及推理阶段的零建图高效前反向融合。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L5-01` · `equivariant_mp_force_backward`（CANN 原型名：`EquivariantMpForceBackward`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L5`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry;MD` · 潜在服务套件：`MindChemistry;MindSPONGE` |
| **从哪来（代表论文 / 项目）** | MACE (NeurIPS 2022) & Meta FAIRChem UMA (2025) — 能量对坐标求导算保守力与位力应力是 MD 模拟的绝对核心 |
| **源模型与关联库 / Issues** | 源模型：`MACE, NequIP, UMA` · 关联库/Issue：`FAIRChem#2305, MindChemistry` |
| **遴选理由** | MLIP训练与MD模拟终极痛点, 测试Forward+Force Backward联合优化能力 |
| **上游源码血统（Pinned SHA）** | 仓库：`ACEsuit/mace` · Commit：`79e484ac46`（完整 SHA `79e484ac46e3de5d061caa8be4de885456b41787`） · 源文件：`mace/modules/symmetric_contraction.py` · 符号：— · 协议：`MIT` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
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
  * **输入（Inputs）**：`pos` (['float32'], shape: `[N, 3]`); `node_feats` (['float32'], shape: `[N, C]`); `src_idx` (['int64'], shape: `[E]`); `dst_idx` (['int64'], shape: `[E]`); `shifts` (['float32'], shape: `[E, 3]`); `basis_freqs` (['float32'], shape: `[K]`); `w_radial` (['float32'], shape: `[K, lmax + 1, C]`); `w_inv` (['float32'], shape: `[lmax + 2, C]`); `w_readout` (['float32'], shape: `[C]`)
  * **输出（Outputs）**：`energy` (['float32'], shape: `[N]`); `forces` (['float32'], shape: `[N, 3]`); `virial` (['float32'], shape: `[3, 3]`)
  * **属性（Attrs）**：`lmax` (default=`2`); `r_cutoff` (default=`5.0`); `p` (default=`6`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.002`, `bfloat16: 0.03125`, `float16: 0.0078125` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
