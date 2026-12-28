# `M1-L5-01`: `pme_full_bspline_fft_force`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L5`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：`torch-pme` (*Loche et al., JCP 2025*)、华为 `MindSPONGE` (*Zhang et al., 2022*)、`OpenMM`、Smooth Particle Mesh Ewald (*Essmann et al., JCP 1995*)

## 数学定义

工业标准平滑粒子网格 Ewald（Smooth Particle Mesh Ewald, SPME）全链路长程静电势能与解析原子力求解算子，支持一般正交/三斜周期性晶胞 `cell` $\in \mathbb{R}^{3 \times 3}$（行向量为晶格基矢 $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$，体积 $V = |\det(\text{cell})|$）。给定 $N$ 个粒子的笛卡尔坐标 `positions` $\in \mathbb{R}^{N \times 3}$、部分电荷 `charges` $\in \mathbb{R}^{N}$、三维网格 $(K_1, K_2, K_3) = (\text{nx}, \text{ny}, \text{nz})$、Ewald 劈裂参数 $\alpha > 0$ 与基数 B 样条阶数 $p \in \{4, 6\}$：

1. **缩放分数坐标与 $p$ 阶基数 B 样条电荷散布（3D B-spline Charge Spread）**：
   $$
   \mathbf{u}_i = \bigl((\mathbf{r}_i\, \text{cell}^{-1}) \bmod 1\bigr) \odot (K_1, K_2, K_3), \qquad \mathbf{g}_i = \lfloor \mathbf{u}_i \rfloor,\quad \mathbf{f}_i = \mathbf{u}_i - \mathbf{g}_i
   $$
   利用 Cox-de Boor 递推计算 $M_p(f_\gamma + s)$ 与导数 $M'_p(f_\gamma + s)$（$s = 0, \dots, p - 1$），将粒子电荷散布至 $p^3$ 个周期网格点：
   $$
   Q[(g_{i,1}-s_1)\bmod K_1,\; (g_{i,2}-s_2)\bmod K_2,\; (g_{i,3}-s_3)\bmod K_3] \mathrel{+}= q_i \prod_{\gamma=1}^{3} M_p(f_{i,\gamma} + s_\gamma)
   $$
2. **3D RFFT 与倒空间影响函数卷积**：
   令倒格矢 $\mathbf{k}(\mathbf{m}) = 2\pi\, \mathbf{m} (\text{cell}^{-1})^T$，B 样条修正模方 $|b_\gamma(m)|^2 = \left|\sum_{k=0}^{p-2} M_p(k+1) e^{2\pi i m k / K_\gamma}\right|^{-2}$，定义倒空间实对称影响函数（$\mathbf{m} = \mathbf{0}$ 置零）：
   $$
   G(\mathbf{m}) = \frac{4\pi}{V |\mathbf{k}(\mathbf{m})|^2} \exp\!\left(-\frac{|\mathbf{k}(\mathbf{m})|^2}{4\alpha^2}\right) \prod_{\gamma=1}^{3} |b_\gamma(m_\gamma)|^2
   $$
   执行三维实数 FFT $\hat{Q} = \operatorname{RFFTN}(Q)$ 与逆变换 $\Phi = \operatorname{IRFFTN}(G \odot \hat{Q},\, s=(K_1, K_2, K_3),\, \text{norm}=\text{"forward"})$，得到倒空间静电势能：
   $$
   E_{\text{rec}} = \frac{1}{2} \sum_{\mathbf{k}} Q_{\mathbf{k}}\, \Phi_{\mathbf{k}}
   $$
3. **3D B 样条解析力聚合（Analytical Force Gather）**：
   因为 $G$ 实对称，$\partial E_{\text{rec}} / \partial Q_{\mathbf{k}} = \Phi_{\mathbf{k}}$，故精确解析原子力 $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E_{\text{rec}}$ 为：
   $$
   F_{i, \gamma}^{\text{frac}} = -q_i K_\gamma \sum_{s_1, s_2, s_3 = 0}^{p-1} \Phi[(\mathbf{g}_i - \mathbf{s}) \bmod \mathbf{K}]\, \frac{\partial}{\partial u_\gamma}\!\left(\prod_{\beta=1}^{3} M_p(f_{i,\beta} + s_\beta)\right), \qquad \mathbf{F}_i = \mathbf{F}_i^{\text{frac}} (\text{cell}^{-1})^T
   $$

## 契约与优化提示
- 高斯静电单位制（$k_e = 1$）；能量 `energy` 输出形状 `[1]`，力 `forces` 输出形状 `[N, 3]`，精确满足 $\mathbf{F} = -\nabla_{\mathbf{r}} E_{\text{rec}}$。
- **全链路系统挑战**：该 L5 算子将不规则粒子原子累加散布（`scatter_add`）、三维混合基 RFFT/IRFFT 与 $p^3$ 邻域插值力聚合端到端耦合；在昇腾 NPU 上需针对电荷散布冲突、3D 网格转置与力回聚做空间网格重排与算子融合。
- 需支持对 `positions` 与 `charges` 的可微梯度（用于长程机器学习力场训练）。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L5-01` · `pme_full_bspline_fft_force`（CANN 原型名：`PmeFullBsplineFftForce`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L5`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`MD;Chemistry;StructuralBio` · 潜在服务套件：`MindSPONGE;CANN_ops-fft` |
| **从哪来（代表论文 / 项目）** | torch-pme (Loche et al., JCP 2025) & MindSPONGE (Zhang et al., 2022) — 工业标准粒子网格 Ewald 长程静电求解 |
| **源模型与关联库 / Issues** | 源模型：`MindSPONGE, OpenMM, Long-range MLIPs` · 关联库/Issue：`torch-pme, MindSPONGE` |
| **遴选理由** | 大体系分子模拟长程静电工业标准, 将不规则粒子散布与3D FFT全链路耦合, 同时命中torch-pme与MindSPONGE |
| **上游源码血统（Pinned SHA）** | 仓库：`lab-cosmo/torch-pme` · Commit：`944cf70971`（完整 SHA `944cf7097155fd7d1241059a26bd4c3e32c4c160`） · 源文件：`src/torchpme/calculators/ewald.py`, `src/torchpme/calculators/pme.py` · 符号：— · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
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
  * **输入（Inputs）**：`positions` (['float32'], shape: `[N, 3]`); `charges` (['float32'], shape: `[N]`); `cell` (['float32'], shape: `[3, 3]`)
  * **输出（Outputs）**：`energy` (['float32'], shape: `[1]`); `forces` (['float32'], shape: `[N, 3]`)
  * **属性（Attrs）**：`nx` (default=`32`); `ny` (default=`32`); `nz` (default=`32`); `alpha` (default=`0.3`); `order` (default=`4`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.002` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
