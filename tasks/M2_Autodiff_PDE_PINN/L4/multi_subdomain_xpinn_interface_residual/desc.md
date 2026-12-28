# `M2-L4-05`: `multi_subdomain_xpinn_interface_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P1，硬核挑战 Batch2）
- **来源模型与代表工作**：XPINNs (*Jagtap & Karniadakis, CiCP 2020*)、SciKernelBench (*AI4Physics@ICML 2026*)、TorchPhysics

## 数学定义

面向复杂多区域/多材料几何与参数化 PDE 代理求解的扩展物理信息神经网络（XPINN）多子域残差与交界面通量连续性拼装算子。设计算域划分为 $S$ 个子域（$s \in \{0, \dots, S-1\}$），各子域拥有独立打包参数的条件场网络 $u_{\theta_s}(x, p): \mathbb{R}^{D_x + D_p} \to \mathbb{R}$（$x$ 为空间坐标，$p$ 为物理控制参数）及材料导热/扩散系数 $\kappa_s > 0$：

1. **各子域内部 PDE 残差**（批量配点 $X_{\text{int}} \in \mathbb{R}^{S \times N_{\text{int}} \times D_x}$，参数 $P_{\text{int}} \in \mathbb{R}^{S \times N_{\text{int}} \times D_p}$，源项 $F_{\text{int}} \in \mathbb{R}^{S \times N_{\text{int}} \times 1}$）：
   $$
   r_{\text{pde}}^{(s)}(x, p) = -\kappa_s \sum_{d=0}^{D_x-1} \frac{\partial^2 u_{\theta_s}(x, p)}{\partial x_d^2} - f_s(x, p) \in \mathbb{R}^{S \times N_{\text{int}} \times 1}
   $$
2. **子域交界面值连续与法向通量连续跳跃**（对每个交界面点 $i$ 及其相邻子域对 $(a_i, b_i) = \text{pair\_idx}[i]$ 与单位法向 $\hat{n}_i \in \mathbb{R}^{D_x}$）：
   $$
   r_{\text{val}, i} = u_{\theta_{a_i}}(x_i, p_i) - u_{\theta_{b_i}}(x_i, p_i) \in \mathbb{R}^{N_{\text{if}} \times 1}
   $$
   $$
   r_{\text{flux}, i} = \kappa_{a_i}\big(\nabla_x u_{\theta_{a_i}}(x_i, p_i) \cdot \hat{n}_i\big) - \kappa_{b_i}\big(\nabla_x u_{\theta_{b_i}}(x_i, p_i) \cdot \hat{n}_i\big) \in \mathbb{R}^{N_{\text{if}} \times 1}
   $$

## 契约与优化提示
- 同时融合多子域批量二阶空间拉普拉斯（对物理控制参数 $p$ 不求空间二阶导）与非规则子域对路由交界面通量拼接，还原真实工业多材料/分区 PINN 调度痛点。
- 交界面通量仅沿空间法向 $\hat{n}_i$ 求导，可利用单 Pass Forward JVP 避免反向求导开销；支持对全部子域打包权重的反向梯度传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L4-05` · `multi_subdomain_xpinn_interface_residual`（CANN 原型名：`MultiSubdomainXpinnInterfaceResidual`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;SolidMechanics;Heat;GeneralPDE` · 潜在服务套件：`MindFlow;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | XPINNs (Jagtap & Karniadakis, CiCP 2020) & SciKernelBench (AI4Physics@ICML 2026) — 多子域交界面通量连续性与参数化 PDE 拼装 |
| **源模型与关联库 / Issues** | 源模型：`XPINN, Domain-Decomposition & Parameter-Dependent PINNs` · 关联库/Issue：`SciKernelBench (L2), TorchPhysics` |
| **遴选理由** | 还原真实工业多区域/参数化PINN调度痛点(多组变长点集+交界面通量融合), 极具工程代表性 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `SciKernelBench (L2), TorchPhysics`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x_int` (['float32'], shape: `[S, N_int, D_space]`); `p_int` (['float32'], shape: `[S, N_int, D_param]`); `f_int` (['float32'], shape: `[S, N_int, 1]`); `x_if` (['float32'], shape: `[N_if, D_space]`); `p_if` (['float32'], shape: `[N_if, D_param]`); `n_if` (['float32'], shape: `[N_if, D_space]`); `pair_idx` (['int64'], shape: `[N_if, 2]`); `kappa` (['float32'], shape: `[S]`); `w_in` (['float32'], shape: `[S, H, D_in]`); `b_in` (['float32'], shape: `[S, H]`); `w_hid` (['float32'], shape: `[S, L_hid, H, H]`); `b_hid` (['float32'], shape: `[S, L_hid, H]`); `w_out` (['float32'], shape: `[S, 1, H]`); `b_out` (['float32'], shape: `[S, 1]`)
  * **输出（Outputs）**：`pde_residual` (['float32'], shape: `[S, N_int, 1]`); `val_jump` (['float32'], shape: `[N_if, 1]`); `flux_jump` (['float32'], shape: `[N_if, 1]`)
  * **属性（Attrs）**：`activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
