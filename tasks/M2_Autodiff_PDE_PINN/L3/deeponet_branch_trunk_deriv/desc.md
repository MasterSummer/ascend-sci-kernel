# `M2-L3-12`: `deeponet_branch_trunk_deriv`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（v1.1 上游源码锚定新增）
- **来源模型与代表工作**：DeepONet (*Lu et al., Nature Machine Intelligence 2021*)、Physics-Informed DeepONet (*Wang et al., Science Advances 2021*)、`lululxvi/deepxde`（`DeepONetCartesianProd`）

## 数学定义

给定笛卡尔积形式的深度算子网络（`DeepONetCartesianProd`），包含两层分支网络（Branch Net）编码输入函数传感器采样 $X_{\text{func}} \in \mathbb{R}^{B \times M}$ 与两层主干网络（Trunk Net）编码空间查询坐标 $X_{\text{loc}} \in \mathbb{R}^{N \times D}$：

$$
b(X_{\text{func}}) = W_{b2}\,\sigma(W_{b1} X_{\text{func}}^\top + b_{b1}) + b_{b2} \in \mathbb{R}^{B \times P}
$$

$$
t(X_{\text{loc}}) = \sigma\!\big(W_{t2}\,\sigma(W_{t1} X_{\text{loc}}^\top + b_{t1}) + b_{t2}\big) \in \mathbb{R}^{N \times P}
$$

其中 $\sigma \in \{\text{tanh}, \text{sin}\}$。分支-主干双线性收缩加输出偏置 $b_{\text{out}} \in \mathbb{R}^{1}$ 给出算子前向预测场 $u \in \mathbb{R}^{B \times N}$，同时计算关于主干空间坐标 $X_{\text{loc}}$ 的一阶空间梯度与二阶拉普拉斯算子：

$$
u_{b, n} = \sum_{p=1}^{P} b_{b, p}\, t_{n, p} + b_{\text{out}}
$$

$$
\left(\nabla_x u\right)_{b, n, d} = \frac{\partial u_{b, n}}{\partial x_{n, d}} = \sum_{p=1}^{P} b_{b, p}\,\frac{\partial t_{n, p}}{\partial x_{n, d}} \in \mathbb{R}^{B \times N \times D}
$$

$$
\left(\Delta_x u\right)_{b, n} = \sum_{d=1}^{D} \frac{\partial^2 u_{b, n}}{\partial x_{n, d}^2} = \sum_{p=1}^{P} b_{b, p}\,\Delta_x t_{n, p} \in \mathbb{R}^{B \times N}
$$

## 契约与优化提示
- 1:1 严格对齐 `lululxvi/deepxde` 中 `DeepONetCartesianProd.merge_branch_trunk` 的双线性收缩与偏置语义。
- **核心优化机会**：由于 $b(X_{\text{func}})$ 与空间坐标 $X_{\text{loc}}$ 无关，Physics-Informed DeepONet 的空间一阶与二阶导数可先沿 Trunk 维度解析求导 $\nabla_x t \in \mathbb{R}^{N \times P \times D}$ 与 $\Delta_x t \in \mathbb{R}^{N \times P}$，再与 $b \in \mathbb{R}^{B \times P}$ 做融合 GEMM/收缩，将自动微分开销从 $O(B \cdot D)$ 降低至与函数批大小 $B$ 无关。
- 除前向输出 `(u, du_dx, laplacian_u)` 外，参考实现在参数开启 `requires_grad=True` 时保持高阶计算图完整以支持端到端物理损失训练。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L3-12` · `deeponet_branch_trunk_deriv`（CANN 原型名：`DeepONetBranchTrunkDeriv`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Heat;SolidMechanics;GeneralPDE` · 潜在服务套件：`MindFlow;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | DeepONet (Lu et al., Nature Machine Intelligence 2021, 7,684 cites) & DeepXDE (SIAM Review 2021, 7.8k PyPI/30d) |
| **源模型与关联库 / Issues** | 源模型：`DeepONet, PI-DeepONet, DeepXDE` · 关联库/Issue：`lululxvi/deepxde` |
| **遴选理由** | 与 FNO 并称神经算子双璧（引用超 FNO），补齐 Branch-Trunk 双流算子缩并及物理导数空白 |
| **上游源码血统（Pinned SHA）** | 仓库：`lululxvi/deepxde` · Commit：`01a6e08795`（完整 SHA `01a6e087953a2587313c42b4805a0ddcd42df1b5`） · 源文件：`deepxde/nn/pytorch/deeponet.py` · 符号：`DeepONetCartesianProd (merge_branch_trunk, forward)` · 协议：`LGPL-2.1` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 2.220e-15`） |
| 开源仓库与活跃度 | `lululxvi/deepxde` · Stars: **4,541★** · 累计 Issue/PR: **2,138** · 最近提交: `2026-11-16` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **7,752** · OpenAlex 实测引用: **7,684**（年均 1537/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x_func` (['float32'], shape: `[B, M]`); `x_loc` (['float32'], shape: `[N, D]`); `w_b1` (['float32'], shape: `[H_b, M]`); `b_b1` (['float32'], shape: `[H_b]`); `w_b2` (['float32'], shape: `[P, H_b]`); `b_b2` (['float32'], shape: `[P]`); `w_t1` (['float32'], shape: `[H_t, D]`); `b_t1` (['float32'], shape: `[H_t]`); `w_t2` (['float32'], shape: `[P, H_t]`); `b_t2` (['float32'], shape: `[P]`); `out_bias` (['float32'], shape: `[1]`)
  * **输出（Outputs）**：`u` (['float32'], shape: `[B, N]`); `du_dx` (['float32'], shape: `[B, N, D]`); `laplacian_u` (['float32'], shape: `[B, N]`)
  * **属性（Attrs）**：`activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
