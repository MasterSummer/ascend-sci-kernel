# `M5-L3-04`: `ewald_reciprocal_sum`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：CACE-LES (*Cheng, Nature Communications / arXiv 2024*)、`torch-pme` (*Loche et al., JCP 2025*)、华为 `MindChemistry` / `MindSPONGE`

## 数学定义

在周期性原子体系（晶胞体积 $V > 0$，Ewald 分裂参数 $\alpha > 0$，库仑常数 $k_e$）中，给定 $N$ 个原子的坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、电荷 $q \in \mathbb{R}^{N}$ 以及 $N_k$ 个倒易空间波矢 $\mathbf{k}_m \in \mathbb{R}^{3}$（$m = 0, \dots, N_k - 1$），计算可微倒易空间 Ewald 长程静电势能 $E_{\text{recip}}$、解析保守力 $\mathbf{F} = -\nabla_{\mathbf{r}} E_{\text{recip}}$ 以及每原子静电势 $\phi = \frac{\partial E_{\text{recip}}}{\partial q}$：

1. **倒易空间影响函数**（对 $\mathbf{k}_m = \mathbf{0}$ 置 $G(\mathbf{0}) = 0$，对应中和背景锡箔边界）：
   $$G(\mathbf{k}_m) = \frac{4\pi k_e}{V}\frac{\exp\!\left(-\|\mathbf{k}_m\|_2^2 / (4\alpha^2)\right)}{\|\mathbf{k}_m\|_2^2}$$
2. **结构因子（纯实数三角分解，100% 适配无复数硬件）**：
   $$C_m = \sum_{j=0}^{N-1} q_j \cos(\mathbf{k}_m \cdot \mathbf{r}_j), \qquad D_m = \sum_{j=0}^{N-1} q_j \sin(\mathbf{k}_m \cdot \mathbf{r}_j)$$
3. **倒易空间静电总能量**：
   $$E_{\text{recip}} = \frac{1}{2}\sum_{m=0}^{N_k - 1} G(\mathbf{k}_m)\bigl(C_m^2 + D_m^2\bigr)$$
4. **解析保守力与每原子静电势**：
   $$\mathbf{F}_j = -\nabla_{\mathbf{r}_j} E_{\text{recip}} = q_j \sum_{m=0}^{N_k - 1} G(\mathbf{k}_m)\bigl[C_m \sin(\mathbf{k}_m \cdot \mathbf{r}_j) - D_m \cos(\mathbf{k}_m \cdot \mathbf{r}_j)\bigr]\mathbf{k}_m$$
   $$\phi_j = \frac{\partial E_{\text{recip}}}{\partial q_j} = \sum_{m=0}^{N_k - 1} G(\mathbf{k}_m)\bigl[C_m \cos(\mathbf{k}_m \cdot \mathbf{r}_j) + D_m \sin(\mathbf{k}_m \cdot \mathbf{r}_j)\bigr]$$

## 契约与物理性质
- **保守力与电势严格一致**：$\mathbf{F} = -\nabla_{\mathbf{r}} E_{\text{recip}}$，$\phi = \nabla_{q} E_{\text{recip}}$，且满足欧拉齐次关系 $E_{\text{recip}} = \frac{1}{2}\sum_j q_j \phi_j$。
- **牛顿第三定律**：$\sum_{j=0}^{N-1} \mathbf{F}_j = \sum_m G(\mathbf{k}_m)(C_m D_m - D_m C_m)\mathbf{k}_m \equiv \mathbf{0}$ 恒成立。
- **平移不变性**：全体原子平移任意常数向量 $\Delta\mathbf{r}$ 不改变 $E_{\text{recip}}$、$\mathbf{F}$ 与 $\phi$。
- **优化提示**：相位矩阵 $\Phi = \mathbf{r}\mathbf{k}^\top$ 与结构因子/力回投影均为标准 GEMM（Cube 友好），配合 $N_k$ 分块与 `sincos` 向量融合可消除 $[N, N_k]$ 中间矩阵 HBM 读写。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L3-04` · `ewald_reciprocal_sum`（CANN 原型名：`EwaldReciprocalSum`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Chemistry;Materials;MD` · 潜在服务套件：`MindChemistry;MindSPONGE` |
| **从哪来（代表论文 / 项目）** | CACE-LES (Cheng, Nature Communications / arXiv 2024) & torch-pme (JCP 2025) — 潜在 Ewald 求和免 DFT 电荷标签捕捉长程静电 |
| **源模型与关联库 / Issues** | 源模型：`CACE-LES, Long-range MLIPs` · 关联库/Issue：`torch-pme, CACE-LES` |
| **遴选理由** | 2025-2026长程机器学习力场(LES)爆款核心层, 需对坐标/电荷/晶胞全可微 |
| **上游源码血统（Pinned SHA）** | 仓库：`lab-cosmo/torch-pme` · Commit：`944cf70971`（完整 SHA `944cf7097155fd7d1241059a26bd4c3e32c4c160`） · 源文件：`src/torchpme/calculators/ewald.py` · 符号：`EwaldCalculator._compute_kspace` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.527e-16`） |
| 开源仓库与活跃度 | `lab-cosmo/torch-pme` · Stars: **84★** · 累计 Issue/PR: **237** · 最近提交: `2026-12-04` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **3,179** · OpenAlex 实测引用: **54**（年均 54/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`pos` (['float32'], shape: `[N, 3]`); `charges` (['float32'], shape: `[N]`); `k_vecs` (['float32'], shape: `[Nk, 3]`)
  * **输出（Outputs）**：`energy` (['float32'], shape: `[1]`); `forces` (['float32'], shape: `[N, 3]`); `potentials` (['float32'], shape: `[N]`)
  * **属性（Attrs）**：`alpha` (default=`0.3`); `volume` (default=`1000.0`); `k_coulomb` (default=`1.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
