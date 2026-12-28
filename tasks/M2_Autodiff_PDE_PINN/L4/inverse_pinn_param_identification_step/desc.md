# `M2-L4-03`: `inverse_pinn_param_identification_step`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Hidden Fluid Mechanics (*Raissi et al., Science 2020*)、DeepXDE、SciKernelBench (*AI4Physics@ICML 2026*)、华为 `MindFlow`

## 数学定义

物理反问题（Inverse PINN 参数反演）联合残差与耦合梯度计算步。给定含待辨识未知物理参数 $\boldsymbol{\lambda}_{\text{phys}} = [\alpha, \nu] \in \mathbb{R}^{2}$（对流系数 $\alpha$ 与扩散/粘性系数 $\nu$）的 $D$ 维时变对流-扩散/Burgers 方程（$D \in \{1, 2\}$），在内部配点 $X_{\text{col}} = [x, t] \in \mathbb{R}^{N_{\text{col}} \times (D+1)}$ 与稀疏观测点 $(X_{\text{obs}}, u_{\text{obs}})$ 上同步计算：

1. **PDE 物理残差**：
   $$
   r_{\text{pde}}(x, t) = \frac{\partial u}{\partial t} + \alpha\, u \sum_{d=0}^{D-1}\frac{\partial u}{\partial x_d} - \nu \sum_{d=0}^{D-1}\frac{\partial^2 u}{\partial x_d^2} \in \mathbb{R}^{N_{\text{col}} \times 1}
   $$
2. **稀疏观测拟合残差与联合目标函数**：
   $$
   r_{\text{obs}} = u_\theta(X_{\text{obs}}) - u_{\text{obs}} \in \mathbb{R}^{N_{\text{obs}} \times 1}, \qquad
   \mathcal{L} = \lambda_{\text{pde}}\,\operatorname{mean}(r_{\text{pde}}^2) + \lambda_{\text{obs}}\,\operatorname{mean}(r_{\text{obs}}^2)
   $$
3. **耦合梯度输出**：单步同步输出关于待反演物理参数的梯度 $\nabla_{(\alpha, \nu)}\mathcal{L} \in \mathbb{R}^{2}$ 与网络输出层权重梯度 $\nabla_{W_{\text{out}}}\mathcal{L} \in \mathbb{R}^{1 \times H}$。

## 契约与优化提示
- 还原地震波速反演、流体粘性反推与无损探伤等真实科研反问题训练步，单次融合前向+高阶导+耦合参数梯度。
- 物理参数梯度 $\nabla_{(\alpha, \nu)}\mathcal{L}$ 可直接由 $r_{\text{pde}}$ 与对流/扩散项内积解析求得，无须额外高阶反向建图。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L4-03` · `inverse_pinn_param_identification_step`（CANN 原型名：`InversePinnParamIdentificationStep`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Electromagnetics;Heat` · 潜在服务套件：`MindFlow;MindElec` |
| **从哪来（代表论文 / 项目）** | Hidden Fluid Mechanics (Raissi et al., Science 2020) — 仅靠少量浓度观测反演完整 3D 速度与压力场 |
| **源模型与关联库 / Issues** | 源模型：`Inverse PINNs (Viscosity/Wave-speed Inversion)` · 关联库/Issue：`SciKernelBench (L2), DeepXDE, MindFlow` |
| **遴选理由** | 工业科研高频反问题(由稀疏观测反推粘性/波速等未知物理场), 耦合网络与物理参数梯度 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `SciKernelBench (L2), DeepXDE, MindFlow`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`xt_col` (['float32'], shape: `[N_col, D+1]`); `xt_obs` (['float32'], shape: `[N_obs, D+1]`); `u_obs` (['float32'], shape: `[N_obs, 1]`); `phys_params` (['float32'], shape: `[2]`); `w_in` (['float32'], shape: `[H, D+1]`); `b_in` (['float32'], shape: `[H]`); `w_hid` (['float32'], shape: `[L_hid, H, H]`); `b_hid` (['float32'], shape: `[L_hid, H]`); `w_out` (['float32'], shape: `[1, H]`); `b_out` (['float32'], shape: `[1]`)
  * **输出（Outputs）**：`pde_residual` (['float32'], shape: `[N_col, 1]`); `obs_residual` (['float32'], shape: `[N_obs, 1]`); `total_loss` (['float32'], shape: `[1]`); `grad_phys` (['float32'], shape: `[2]`); `grad_w_out` (['float32'], shape: `[1, H]`)
  * **属性（Attrs）**：`lambda_pde` (default=`1.0`); `lambda_obs` (default=`1.0`); `activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
