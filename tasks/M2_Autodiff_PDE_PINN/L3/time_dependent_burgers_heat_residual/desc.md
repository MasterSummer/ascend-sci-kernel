# `M2-L3-07`: `time_dependent_burgers_heat_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、SciKernelBench (*AI4Physics@ICML 2026*)、华为 `MindFlow`

## 数学定义

一维时变粘性 Burgers 方程（当非线性系数 $\alpha = 0$ 时退化为时变热传导方程）的 PINN 物理残差算子。给定标量场网络 $u_\theta(x, t): \mathbb{R}^2 \to \mathbb{R}$ 与批量时空采样点 $X = [x, t] \in \mathbb{R}^{N \times 2}$，同步计算场值 $u$ 与 PDE 残差 $r$:

$$
r(x, t) = \frac{\partial u}{\partial t} + \alpha\, u \frac{\partial u}{\partial x} - \nu \frac{\partial^2 u}{\partial x^2} \in \mathbb{R}^{N \times 1}
$$

其中 $\nu > 0$ 为运动粘性/热扩散系数（经典 Burgers 基准 $\nu = 0.01/\pi$），$\alpha \in \mathbb{R}$ 为对流非线性系数（`1.0` 对应粘性 Burgers，`0.0` 对应纯热传导方程）。

## 契约与优化提示
- 同时包含**时间一阶导 $\partial_t u$**、**空间一阶导 $\partial_x u$**、**非线性对流 $u\partial_x u$** 与 **空间二阶导 $\partial_{xx} u$**，是衔接单微分原语与完整 2D/3D Navier-Stokes 残差的最佳时变过渡题。
- 需支持对网络权重 `(w_i, b_i)` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L3-07` · `time_dependent_burgers_heat_residual`（CANN 原型名：`TimeDependentBurgersHeatResidual`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Heat;GeneralPDE` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | PINNs (Raissi et al., JCP 2019) & SciKernelBench (AI4Physics@ICML 2026) — 空间二阶导与时间一阶导耦合的轻量化时变 PDE 标杆 |
| **源模型与关联库 / Issues** | 源模型：`Burgers/Heat Time-Dependent PINNs, TorchPhysics` · 关联库/Issue：`SciKernelBench (L2), TorchPhysics, MindFlow` |
| **遴选理由** | 填补单微分原语到完整NS之间的轻量时变PDE过渡阶梯, 极适合作为Agent首个完整时变PINN融合题 |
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
  * **输入（Inputs）**：`xt` (['float32'], shape: `[N, 2]`); `w_in` (['float32'], shape: `[H, 2]`); `b_in` (['float32'], shape: `[H]`); `w_hid` (['float32'], shape: `[L_hid, H, H]`); `b_hid` (['float32'], shape: `[L_hid, H]`); `w_out` (['float32'], shape: `[1, H]`); `b_out` (['float32'], shape: `[1]`)
  * **输出（Outputs）**：`u` (['float32'], shape: `[N, 1]`); `residual` (['float32'], shape: `[N, 1]`)
  * **属性（Attrs）**：`nu` (default=`0.00318309886`); `alpha` (default=`1.0`); `activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
