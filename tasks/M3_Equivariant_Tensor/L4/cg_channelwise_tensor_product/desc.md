# `M3-L4-01`: `cg_channelwise_tensor_product`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：NequIP (*Batzner et al., Nat. Commun. 2022*)、MACE (*NeurIPS 2022*)、OpenEquivariance (*SIAM ACDA 2025*)、NVIDIA cuEquivariance

## 数学定义

实现 3D 等变图网络的核心瓶颈算子——**稀疏 Clebsch-Gordan 通道逐对（`"uvu"` / Channelwise）张量积**。给定边上的节点不可约表示特征 $X \in \mathbb{R}^{E \times D_1 \times C}$（`ir_mul` 布局，$D_1 = (L_1 + 1)^2$）、边球谐特征 $Y \in \mathbb{R}^{E \times D_2}$（$D_2 = (L_2 + 1)^2$）以及每条边、每条有效耦合路径、每个通道的径向权重 $W \in \mathbb{R}^{E \times P \times C}$：

1. **有效角动量耦合路径集合** $\mathcal{P} = \{p = (l_1, l_2, l_3)\}$（按字典序排列）：
   - $0 \le l_1 \le L_1$，$0 \le l_2 \le L_2$，$0 \le l_3 \le L_{\text{out}}$；
   - 三角选择定则：$|l_1 - l_2| \le l_3 \le l_1 + l_2$；
   - 当 `parity_even_only=True` 时，满足 $O(3)$ 真张量宇称守恒 $(l_1 + l_2 + l_3) \equiv 0 \pmod{2}$。

2. **实 Clebsch-Gordan 通道张量积**：
   $$
   Z^{(l_3)}_{e, m_3, c} = \sum_{p = (l_1, l_2, l_3) \in \mathcal{P}} \alpha_p \, W_{e, p, c} \sum_{m_1 = -l_1}^{l_1} \sum_{m_2 = -l_2}^{l_2} C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3} \, X^{(l_1)}_{e, m_1, c} \, Y^{(l_2)}_{e, m_2}
   $$
   其中：
   - $C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3}$ 为与 `M3-L2-01`/`M3-L2-02` 实球谐基严格一致的标准正交实 Clebsch-Gordan 系数张量（由 Racah 精确阶乘公式经酉变换 $U^{(l)}$ 解析构造，满足 $\sum_{m_1, m_2} (C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3})^2 = 1$）；
   - $\alpha_p = 1 / \sqrt{N_{\text{paths}}(l_3)}$ 为按目标阶数 $l_3$ 路径数的 `e3nn` 风格方差归一化系数。

## 契约与优化提示
- 支持 $0 \le L_1, L_2, L_{\text{out}} \le 4$；总路径数 $P = |\mathcal{P}|$ 由 `(lmax_in, lmax_sh, lmax_out, parity_even_only)` 唯一确定。
- 严格满足 $SO(3)$ 旋转等变性 $\operatorname{TP}(D(R)X, D(R)Y, W) = D(R)\operatorname{TP}(X, Y, W)$；当 `parity_even_only=True` 时同时严格满足 $O(3)$ 反演等变性。
- 利用 Clebsch-Gordan 张量的高度稀疏性并先缩并 $Y$（$M^{(p)}_{e, m_1, m_3} = \sum_{m_2} C^{(p)}_{m_1, m_2, m_3} Y^{(l_2)}_{e, m_2}$）再与 $X$ 作用，可将含通道 $C$ 的计算复杂度由 $O(L^6 C)$ 降至 $O(L^5 C)$，并极大减少片上寄存器占用。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L4-01` · `cg_channelwise_tensor_product`（CANN 原型名：`CgChannelwiseTensorProduct`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry;StructuralBio` · 潜在服务套件：`MindChemistry` |
| **从哪来（代表论文 / 项目）** | NequIP (Batzner et al., Nature Communications 2022) & OpenEquivariance (SIAM ACDA 2025) — 等变 GNN 核心算子，占时常超 50% |
| **源模型与关联库 / Issues** | 源模型：`MACE, NequIP, Allegro, DiffDock` · 关联库/Issue：`cuEquivariance, OpenEquivariance, e3nn` |
| **遴选理由** | 材料/化学MLIP头号瓶颈(占端到端40-60%), cuEq/OpenEq相对e3nn提速5-10x |
| **上游源码血统（Pinned SHA）** | 仓库：`e3nn/e3nn` · Commit：`2aa7f58440`（完整 SHA `2aa7f58440a06b15352a2cbce01fa4c26f824969`） · 源文件：`e3nn/o3/_spherical_harmonics.py`, `e3nn/o3/_wigner.py`, `e3nn/o3/_linear.py` · 符号：— · 协议：`MIT` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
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
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[E, (lmax_in + 1)^2, C]`); `y` (['float32', 'bfloat16', 'float16'], shape: `[E, (lmax_sh + 1)^2]`); `weights` (['float32', 'bfloat16', 'float16'], shape: `[E, P, C]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[E, (lmax_out + 1)^2, C]`)
  * **属性（Attrs）**：`lmax_in` (default=`2`); `lmax_sh` (default=`2`); `lmax_out` (default=`2`); `parity_even_only` (default=`True`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
