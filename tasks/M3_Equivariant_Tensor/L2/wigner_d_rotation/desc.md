# `M3-L2-02`: `wigner_d_rotation`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L2`（P1，昇腾挑战 Batch2）
- **来源模型与代表工作**：`e3nn/e3nn` (`e3nn.o3.wigner_D`)、Meta FAIRChem UMA (`quaternion_wigner_utils.py`, *2025*)、eSCN (*Passaro & Zitnick, ICML 2023*)、EquiformerV2 (*Liao et al., ICLR 2024*)

## 数学定义

在 $SO(2)$ 降阶等变图网络（eSCN / EquiformerV2 / UMA）中，每条边 $e \in \{0, \dots, E-1\}$ 均关联一个局部坐标旋转矩阵 $R_e \in SO(3)$。本算子严格遵循 **`e3nn.o3.wigner_D` 实不可约表示约定**（与 `M3-L2-01` `spherical_harmonics_3d` 共享同一 $y$-极轴实球谐基，满足 $D^{(1)}(R) \equiv R$），构造块对角实 **Wigner-D 矩阵** $D^{(l)}(R_e) \in SO(2l+1)$（$l = 0, \dots, L_{\max}$），并作用于球张量特征 $X \in \mathbb{R}^{E \times (L_{\max}+1)^2 \times C}$：

$$
Y_{e, l, m, c} =
\begin{cases}
\sum_{m'=-l}^{l} D^{(l)}_{m, m'}(R_e) \, X_{e, l, m', c}, & \text{inverse}=\text{False} \\
\sum_{m'=-l}^{l} D^{(l)}_{m', m}(R_e) \, X_{e, l, m', c}, & \text{inverse}=\text{True}
\end{cases}
$$

采用 **`e3nn` YXY 欧拉分解 + Pinchon-Hoggan 因子分解**高效计算实 Wigner-D 作用：
将任意 $R \in SO(3)$ 分解为 `e3nn` 标准 YXY 欧拉角 $R = R_y(\alpha) R_x(\beta) R_y(\gamma)$（包含 $\beta \in \{0, \pi\}$ 万向节锁平滑分支，通过矩阵元素与 Chebyshev 递推直接构造 $(\cos m\theta, \sin m\theta)$，无需三角函数调用），利用 `e3nn` 生成元恒等式 $D_x^{(l)}(\beta) = J^{(l)} D_y^{(l)}(\beta) (J^{(l)})^T$（其中 $J^{(l)} = \exp(-\frac{\pi}{2} X_{\text{e3nn}, z}^{(l)}) \in O(2l+1)$ 为固定常量正交矩阵）得到：
$$
D^{(l)}(R) = D_y^{(l)}(\alpha) \, J^{(l)} \, D_y^{(l)}(\beta) \, (J^{(l)})^T \, D_y^{(l)}(\gamma)
$$
其中 $D_y^{(l)}(\theta) = \exp(\theta X_{\text{e3nn}, y}^{(l)})$ 仅在每对 $(-m, +m)$ 分量上执行 $2 \times 2$ 平面旋转（$O(l)$ 复杂度）：
$$
\begin{pmatrix} y_{-m} \\ y_{+m} \end{pmatrix} =
\begin{pmatrix} \cos(m\theta) & \sin(m\theta) \\ -\sin(m\theta) & \cos(m\theta) \end{pmatrix}
\begin{pmatrix} x_{-m} \\ x_{+m} \end{pmatrix}, \qquad y_0 = x_0
$$

## 契约与优化提示
- 输入 `rot_mat` 为满足 $R^T R = I, \det(R) = +1$ 的 $SO(3)$ 旋转矩阵；支持 $1 \le L_{\max} \le 6$。
- 与 `M3-L2-01` (`spherical_harmonics_3d`) 及 Meta FAIRChem UMA 四元数 Wigner-D 严格共享同一 `e3nn` 实球谐基约定，满足 $D^{(1)}(R) = R$ 与 $Y_l(R\hat{\mathbf{r}}) = D^{(l)}(R) Y_l(\hat{\mathbf{r}})$。
- 严格满足群同态 $D(R_1 R_2) = D(R_1) D(R_2)$ 与正交性 $D(R)^T = D(R^{-1})$。
- 将三步 $D_y$ 平面旋转与两步小矩阵常系数乘 $J^{(l)}$ 融合在片上寄存器/UB 中，可显著降低高阶 $L \ge 4$ 的 Launch 开销与 HBM 读写。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L2-02` · `wigner_d_rotation`（CANN 原型名：`WignerDRotation`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L2`** · 优先级 `P1` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry` · 潜在服务套件：`MindChemistry` |
| **从哪来（代表论文 / 项目）** | eSCN (Passaro & Zitnick, ICML 2023) & EquiformerV2 (ICLR 2024) — 动态旋转特征以将 SO(3) 卷积降阶为 SO(2) |
| **源模型与关联库 / Issues** | 源模型：`EquiformerV2, eSCN, UMA` · 关联库/Issue：`FAIRChem` |
| **遴选理由** | SO(2)等变架构将节点对齐边轴的核心步骤, 高阶L profiling占比显著 |
| **上游源码血统（Pinned SHA）** | 仓库：`e3nn/e3nn` · Commit：`2aa7f58440`（完整 SHA `2aa7f58440a06b15352a2cbce01fa4c26f824969`） · 源文件：`e3nn/o3/_wigner.py` · 符号：`wigner_D / so3_generators / su2_generators / change_basis_real_to_complex` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.048e-13`） |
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
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[E, (lmax + 1)^2, C]`); `rot_mat` (['float32', 'bfloat16', 'float16'], shape: `[E, 3, 3]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[E, (lmax + 1)^2, C]`)
  * **属性（Attrs）**：`lmax` (default=`4`); `inverse` (default=`False`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
