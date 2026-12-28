# `M5-L2-01`: `bonded_angle_dihedral_force`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：华为 `MindSPONGE`（CUDA & Ascend 原生定制核）、OpenMM、TorchMD（AMBER/CHARMM 力场）

## 数学定义

在经典全原子生物大分子力场（AMBER / CHARMM）中，同步计算 **2-体简谐键长**、**3-体简谐键角** 与 **4-体周期扭转二面角** 三类共价键合项的势能与解析保守力，并将各原子所受合力累加至 `forces [N, 3]`，输出分量势能 `energy = [E_bond, E_angle, E_dihedral]`：

1. **2-体简谐键长（Bonds）**：对键 $(i, j)$ 与参数 $(k_b, r_0)$，记 $\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$、$r = \|\mathbf{r}_{ij}\|_2$：
   $$E_{\text{bond}} = \frac{1}{2} k_b (r - r_0)^2, \qquad \mathbf{F}_i = -k_b (r - r_0) \frac{\mathbf{r}_{ij}}{r}, \qquad \mathbf{F}_j = -\mathbf{F}_i$$
2. **3-体简谐键角（Valence Angles）**：对角 $(i, j, k)$（顶点为 $j$）与参数 $(k_\theta, \theta_0)$，记 $\mathbf{u} = \mathbf{r}_i - \mathbf{r}_j$、$\mathbf{v} = \mathbf{r}_k - \mathbf{r}_j$、$\hat{\mathbf{u}} = \mathbf{u}/u$、$\hat{\mathbf{v}} = \mathbf{v}/v$、$c = \hat{\mathbf{u}} \cdot \hat{\mathbf{v}}$、$\theta = \arccos(c)$：
   $$E_{\text{angle}} = \frac{1}{2} k_\theta (\theta - \theta_0)^2$$
   $$\mathbf{F}_i = \frac{k_\theta (\theta - \theta_0)}{\sin\theta}\frac{\hat{\mathbf{v}} - c\hat{\mathbf{u}}}{u}, \qquad \mathbf{F}_k = \frac{k_\theta (\theta - \theta_0)}{\sin\theta}\frac{\hat{\mathbf{u}} - c\hat{\mathbf{v}}}{v}, \qquad \mathbf{F}_j = -(\mathbf{F}_i + \mathbf{F}_k)$$
3. **4-体周期二面角（Periodic Proper Dihedrals，Blondel-Karplus 稳定形式）**：对四元组 $(i, j, k, l)$ 与参数 $(k_\phi, n, \delta)$，记 $\mathbf{b}_1 = \mathbf{r}_j - \mathbf{r}_i$、$\mathbf{b}_2 = \mathbf{r}_k - \mathbf{r}_j$、$\mathbf{b}_3 = \mathbf{r}_l - \mathbf{r}_k$，法向量 $\mathbf{m} = \mathbf{b}_1 \times \mathbf{b}_2$、$\mathbf{n} = \mathbf{b}_2 \times \mathbf{b}_3$，扭转角 $\phi = \operatorname{atan2}\bigl(\|\mathbf{b}_2\|(\mathbf{b}_1 \cdot \mathbf{n}),\; \mathbf{m}\cdot\mathbf{n}\bigr)$：
   $$E_{\text{dih}} = k_\phi\bigl[1 + \cos(n\phi - \delta)\bigr], \qquad \frac{dE_{\text{dih}}}{d\phi} = -k_\phi n \sin(n\phi - \delta)$$
   记 $\mathbf{g}_i = -\frac{\|\mathbf{b}_2\|}{\|\mathbf{m}\|^2}\mathbf{m}$、$\mathbf{g}_l = +\frac{\|\mathbf{b}_2\|}{\|\mathbf{n}\|^2}\mathbf{n}$，则：
   $$\mathbf{g}_k = \frac{\mathbf{b}_1 \cdot \mathbf{b}_2}{\|\mathbf{b}_2\|^2}\mathbf{g}_i - \left(1 + \frac{\mathbf{b}_3 \cdot \mathbf{b}_2}{\|\mathbf{b}_2\|^2}\right)\mathbf{g}_l, \qquad \mathbf{g}_j = -(\mathbf{g}_i + \mathbf{g}_k + \mathbf{g}_l), \qquad \mathbf{F}_a = -\frac{dE_{\text{dih}}}{d\phi}\mathbf{g}_a$$

## 契约与物理性质
- **保守力严格一致**：$\mathbf{F} = -\nabla_{\mathbf{r}} (E_{\text{bond}} + E_{\text{angle}} + E_{\text{dihedral}})$。
- **牛顿第三定律与角动量守恒**：所有键/角/二面角仅依赖内坐标，总内力 $\sum_i \mathbf{F}_i = \mathbf{0}$ 且总内力矩 $\sum_i \mathbf{r}_i \times \mathbf{F}_i = \mathbf{0}$ 严格成立。
- **优化提示**：重点考察融合三类键合拓扑的向量化几何计算（叉积/点积/`atan2`）与高效原子力 Scatter 累加。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L2-01` · `bonded_angle_dihedral_force`（CANN 原型名：`BondedAngleDihedralForce`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L2`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`MD;StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | 华为 MindSPONGE (CUDA & Ascend 原生定制核) & OpenMM — 维持共价键长、键角与二面角扭转的经典力学项 |
| **源模型与关联库 / Issues** | 源模型：`MindSPONGE, OpenMM, TorchMD` · 关联库/Issue：`MindSPONGE` |
| **遴选理由** | MindSPONGE在CUDA和Ascend均手写自定义核的经典分子力学项 |
| **上游源码血统（Pinned SHA）** | 仓库：`openmm/openmm & mindspore-ai/mindsponge (Blondel-Karplus standard molecular mechanics formulation)` · Commit：`standard-t`（完整 SHA `standard-textbook-formulation`） · 源文件：`ReferenceBondIxn / ReferenceAngleIxn / ReferenceProperDihedralIxn (OpenMM); BondEnergy / AngleEnergy / DihedralEnergy (MindSPONGE)` · 符号：`harmonic_bond + harmonic_angle + periodic_proper_dihedral (Blondel & Karplus, J. Comput. Chem. 1996)` · 协议：`MIT / Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 上游库与生态引用 | `MindSPONGE`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`pos` (['float32'], shape: `[N, 3]`); `bond_idx` (['int32'], shape: `[N_b, 2]`); `bond_params` (['float32'], shape: `[N_b, 2]`); `angle_idx` (['int32'], shape: `[N_a, 3]`); `angle_params` (['float32'], shape: `[N_a, 2]`); `dihedral_idx` (['int32'], shape: `[N_d, 4]`); `dihedral_params` (['float32'], shape: `[N_d, 3]`)
  * **输出（Outputs）**：`forces` (['float32'], shape: `[N, 3]`); `energy` (['float32'], shape: `[3]`)
  * **属性（Attrs）**：无
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
