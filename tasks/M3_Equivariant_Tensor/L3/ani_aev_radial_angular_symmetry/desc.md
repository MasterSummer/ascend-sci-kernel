# `M3-L3-03`: `ani_aev_radial_angular_symmetry`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（v1.1 源码落地）
- **来源模型与代表工作**：`aiqm/torchani` (`AEVComputer`, `ANIRadial`, `ANIAngular`, *Gao et al., J. Chem. Inf. Model. 2020*)、ANI-1 / ANI-1x / ANI-2x (*Smith et al., Chem. Sci. 2017*)、Behler-Parrinello 对称函数 (*PRL 2007*)

## 数学定义

严格遵循 **`aiqm/torchani`** (`torchani/aev/_computer.py` 与 `torchani/aev/_terms.py`) 实现 Behler-Parrinello / ANI 修正型 **2-体径向 + 3-体角向原子环境向量（Atomic Environment Vector, AEV）** 描述符。给定批量分子坐标 $\mathbf{R} \in \mathbb{R}^{B \times A \times 3}$ 与元素索引 $z \in \{0, \dots, S-1\}^{B \times A}$（填充原子 $z=-1$ 跳过）：

1. **余弦截断函数（Cosine Cutoff）**：
   $$
   f_c(R_{ij}; R_C) =
   \begin{cases}
   \tfrac{1}{2}\left[\cos\!\left(\dfrac{\pi R_{ij}}{R_C}\right) + 1\right], & R_{ij} < R_C \\
   0, & R_{ij} \ge R_C
   \end{cases}
   $$
2. **2-体径向对称函数**（含 NeuroChem / TorchANI `0.25` 缩放系数，按邻居物种 $s_j \in \{0, \dots, S-1\}$ 分通道累加）：
   $$
   G^{R}_{i, s, m} = \sum_{\substack{j \ne i,\, z_j = s \\ R_{ij} < R_C^R}} 0.25 \cdot \exp\!\left(-\eta_R (R_{ij} - R_m^R)^2\right) f_c(R_{ij}; R_C^R)
   $$
   拼接为形状 $[B, A, S \cdot M_r]$ 的径向子向量。
3. **3-体修正角向对称函数**（对中心原子 $i$ 的所有无序邻居对 $\{j, k\}$，$j < k$ 且 $R_{ij}, R_{ik} < R_C^A$，按无序物种对上三角通道 $\mathrm{triu}(z_j, z_k) \in \{0, \dots, \tfrac{S(S+1)}{2}-1\}$ 累加）：
   - 夹角计算采用 TorchANI 数值防 NaN 约定：
     $$
     \cos\theta_{ijk} = \frac{\mathbf{r}_{ij} \cdot \mathbf{r}_{ik}}{\max(R_{ij} R_{ik}, 10^{-10})}, \qquad \tilde{\theta}_{ijk} = \arccos(0.95 \cos\theta_{ijk})
     $$
   - 角向项与径向平均项外积后乘截断积 $f_c(R_{ij}; R_C^A) f_c(R_{ik}; R_C^A)$：
     $$
     G^{A}_{i, p, a, t} = \sum_{\substack{j < k,\, j,k \ne i \\ \mathrm{triu}(z_j, z_k) = p \\ R_{ij}, R_{ik} < R_C^A}}
     2 \left(\frac{1 + \cos(\tilde{\theta}_{ijk} - \theta_t)}{2}\right)^{\zeta}
     \exp\!\left(-\eta_A \left(\frac{R_{ij} + R_{ik}}{2} - R_a^A\right)^2\right)
     f_c(R_{ij}; R_C^A)\, f_c(R_{ik}; R_C^A)
     $$
   按 $(p, a, t)$ 展平为 $[B, A, \tfrac{S(S+1)}{2} M_a M_t]$，并与径向部分沿最后一维拼接输出完整 `aev`。

## 契约与优化提示
- 要求 $R_C^A \le R_C^R$、`coords.shape == [B, A, 3]`、`species.shape == [B, A]`。
- 严格满足 $E(3)$ 刚体旋转/平移/镜像不变性与原子置换等变性，并支持对 `coords` 的端到端求导（分子力 $\mathbf{F} = -\nabla_{\mathbf{R}} E$）。
- 硬件实现可通过半邻居表筛选与中心原子局部邻居块（类似 cuAEV）避免 $O(B A^3)$ 稠密三元组展开，并融合径向/角向 `index_add` 累加。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L3-03` · `ani_aev_radial_angular_symmetry`（CANN 原型名：`AniAevRadialAngularSymmetry`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Chemistry;Materials;MD` · 潜在服务套件：`MindChemistry;MindSPONGE` |
| **从哪来（代表论文 / 项目）** | TorchANI (Gao et al., JCIM 2020, 6.4k PyPI/30d, 723 issues) & ANI-1 (Chem. Sci. 2017) — 自带手写 cuaev CUDA 核 |
| **源模型与关联库 / Issues** | 源模型：`TorchANI (ANI-1x / ANI-2x), OpenMM-Torch` · 关联库/Issue：`aiqm/torchani (cuaev), openmm/NNPOps` |
| **遴选理由** | 与 Deepwave 同基因的 PyTorch+手写 CUDA 双后端化学库，昇腾无 cuaev 核，三体角向计算融合收益巨大 |
| **上游源码血统（Pinned SHA）** | 仓库：`aiqm/torchani` · Commit：`eaea59d002`（完整 SHA `eaea59d00271346e81e06dd23d2c4dc64f0d1e41`） · 源文件：`torchani/aev/_computer.py` · 符号：`AEVComputer._pyaev_compute_from_neighbors / _collect_radial / _collect_angular` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 2.220e-16`） |
| 开源仓库与活跃度 | `aiqm/torchani` · Stars: **568★** · 累计 Issue/PR: **723** · 最近提交: `2026-12-18` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **6,440** · OpenAlex 实测引用: **402**（年均 67/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`coords` (['float32', 'bfloat16', 'float16'], shape: `[B, A, 3]`); `species` (['int64'], shape: `[B, A]`); `radial_shifts` (['float32', 'bfloat16', 'float16'], shape: `[M_r]`); `angular_shifts` (['float32', 'bfloat16', 'float16'], shape: `[M_a]`); `angular_sections` (['float32', 'bfloat16', 'float16'], shape: `[M_t]`)
  * **输出（Outputs）**：`aev` (['float32', 'bfloat16', 'float16'], shape: `[B, A, num_species * M_r + (num_species * (num_species + 1) / 2) * M_a * M_t]`)
  * **属性（Attrs）**：`num_species` (default=`4`); `radial_cutoff` (default=`5.2`); `angular_cutoff` (default=`3.5`); `radial_eta` (default=`16.0`); `angular_eta` (default=`8.0`); `angular_zeta` (default=`32.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
