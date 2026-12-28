# `M2-L4-01`: `pinn_navier_stokes_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、华为 `MindFlow`、SciKernelBench (*AI4Physics@ICML 2026*)、NVIDIA `PhysicsNeMo`

## 数学定义

完整 2D/3D 不可压缩非定常 Navier-Stokes 方程 PINN 物理残差算子。给定空间维度 $D \in \{2, 3\}$ 与耦合场网络 $f_\theta: \mathbb{R}^{D+1} \to \mathbb{R}^{D+1}$，输入批量时空配点 $X = [x_1, \dots, x_D, t] \in \mathbb{R}^{N \times (D+1)}$，输出速度矢量 $\mathbf{u} = (u_1, \dots, u_D)$ 与压力标量 $p$，并在运动粘性系数 $\nu > 0$（密度 $\rho = 1$）下同步计算动量残差与不可压缩连续性残差：

$$
r_{\text{cont}}(x, t) = \nabla \cdot \mathbf{u} = \sum_{d=0}^{D-1} \frac{\partial u_d}{\partial x_d} \in \mathbb{R}^{N \times 1}
$$

$$
r_{\text{mom}, i}(x, t) = \frac{\partial u_i}{\partial t} + \sum_{j=0}^{D-1} u_j \frac{\partial u_i}{\partial x_j} + \frac{\partial p}{\partial x_i} - \nu \sum_{j=0}^{D-1} \frac{\partial^2 u_i}{\partial x_j^2} \in \mathbb{R}^{N \times D}
$$

## 契约与优化提示
- 流体力学最具代表性的端到端强形式 PINN 残差标杆，集成了时间一阶导、压力梯度、速度全雅可比、非线性对流项、散度项与速度矢量拉普拉斯扩散项。
- 单 Pass 融合共享全部速度一阶导与网络激活缓存，避免反复反向遍历计算图；支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L4-01` · `pinn_navier_stokes_residual`（CANN 原型名：`PinnNavierStokesResidual`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | PINNs (Raissi et al., JCP 2019) & 华为 MindFlow / SciKernelBench (ICML 2026) — 流体力学最具代表性的完整 PINN 残差 |
| **源模型与关联库 / Issues** | 源模型：`MindFlow, PhysicsNeMo, TorchPhysics` · 关联库/Issue：`SciKernelBench (L2), MindFlow` |
| **遴选理由** | 完整流体PINN端到端残差标杆, 强对接MindFlow, 强制实现诚实度审计(禁回退autograd.grad) |
| **上游源码血统（Pinned SHA）** | 仓库：`Qewton-Labs/torchphysics` · Commit：`fc22194196`（完整 SHA `fc2219419686ed717a3e2840c505012f65394ad6`） · 源文件：`src/torchphysics/utils/differentialoperators/differentialoperators.py` · 符号：— · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 开源仓库与活跃度 | `Qewton-Labs/torchphysics` · Stars: **472★** · 累计 Issue/PR: **52** · 最近提交: `2026-06-12` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **195** · OpenAlex 实测引用: **452**（年均 452/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`xt` (['float32'], shape: `[N, D+1]`); `w_in` (['float32'], shape: `[H, D+1]`); `b_in` (['float32'], shape: `[H]`); `w_hid` (['float32'], shape: `[L_hid, H, H]`); `b_hid` (['float32'], shape: `[L_hid, H]`); `w_out` (['float32'], shape: `[D+1, H]`); `b_out` (['float32'], shape: `[D+1]`)
  * **输出（Outputs）**：`up` (['float32'], shape: `[N, D+1]`); `r_momentum` (['float32'], shape: `[N, D]`); `r_continuity` (['float32'], shape: `[N, 1]`)
  * **属性（Attrs）**：`nu` (default=`0.01`); `activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
