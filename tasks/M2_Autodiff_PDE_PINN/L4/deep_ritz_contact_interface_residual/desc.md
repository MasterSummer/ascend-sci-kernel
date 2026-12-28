# `M2-L4-02`: `deep_ritz_contact_interface_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Deep Ritz Method (*Weinan E & Yu, Commun. Math. Stat. 2018*)、SciKernelBench (*AI4Physics@ICML 2026*)、TorchPhysics

## 数学定义

变分能量泛函最小化（Deep Ritz）与非光滑单边接触不等式/界面跳跃约束融合算子。给定标量场网络 $u_\theta: \mathbb{R}^D \to \mathbb{R}$，在三类异构点集上同步计算：

1. **内部区域 Deep Ritz 变分能量密度**（$x \in \Omega$，刚度/扩散系数 $\kappa(x) > 0$，载荷源项 $f(x)$）：
   $$
   e_{\text{ritz}}(x) = \frac{1}{2}\kappa(x)\|\nabla u_\theta(x)\|_2^2 - f(x)\, u_\theta(x) \in \mathbb{R}^{N_{\text{dom}} \times 1}
   $$
2. **Signorini 单边接触不等式惩罚残差**（障碍物间隙 $u \ge g_{\text{obs}}$）：
   $$
   r_{\text{contact}}(x) = \max\big(0,\, g_{\text{obs}}(x) - u_\theta(x)\big) \in \mathbb{R}^{N_{\text{con}} \times 1}
   $$
3. **材料/区域界面值与法向通量跳跃残差**（单位法向 $\hat{n}$，目标值 $u_{\text{tgt}}$，目标通量 $q_{\text{tgt}}$）：
   $$
   r_{\text{if}}(x) = \big[\, u_\theta(x) - u_{\text{tgt}}(x),\; \nabla u_\theta(x)\cdot \hat{n}(x) - q_{\text{tgt}}(x) \,\big] \in \mathbb{R}^{N_{\text{if}} \times 2}
   $$
4. **联合变分能量目标函数**：
   $$
   \mathcal{L} = \operatorname{mean}(e_{\text{ritz}}) + \frac{\beta_c}{2}\operatorname{mean}(r_{\text{contact}}^2) + \frac{\beta_{\text{if}}}{2}\operatorname{mean}\!\left(r_{\text{if}, 0}^2 + r_{\text{if}, 1}^2\right) \in \mathbb{R}^{1}
   $$

## 契约与优化提示
- 区别于强形式二阶导 PDE，Deep Ritz 仅需一阶空间梯度能量项，但同时耦合异构点集（区域/接触面/界面）与非光滑单边 ReLU 惩罚。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L4-02` · `deep_ritz_contact_interface_residual`（CANN 原型名：`DeepRitzContactInterfaceResidual`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`SolidMechanics;Materials;GeneralPDE` · 潜在服务套件：`General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | Deep Ritz Method (Weinan E & Yu, Commun. Math. Stat. 2018) & SciKernelBench (ICML 2026) — 变分能量最小化与界面/接触约束 |
| **源模型与关联库 / Issues** | 源模型：`Deep Ritz, Contact Mechanics, Interface PDEs` · 关联库/Issue：`SciKernelBench (L2), TorchPhysics` |
| **遴选理由** | 覆盖区别于强形式PDE的变分能量最小化、接触不等式约束与介质界面跳跃问题 |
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
  * **输入（Inputs）**：`x_dom` (['float32'], shape: `[N_dom, D]`); `f_dom` (['float32'], shape: `[N_dom, 1]`); `kappa_dom` (['float32'], shape: `[N_dom, 1]`); `x_contact` (['float32'], shape: `[N_con, D]`); `g_obstacle` (['float32'], shape: `[N_con, 1]`); `x_if` (['float32'], shape: `[N_if, D]`); `n_if` (['float32'], shape: `[N_if, D]`); `u_if_target` (['float32'], shape: `[N_if, 1]`); `q_if_target` (['float32'], shape: `[N_if, 1]`); `w_in` (['float32'], shape: `[H, D]`); `b_in` (['float32'], shape: `[H]`); `w_hid` (['float32'], shape: `[L_hid, H, H]`); `b_hid` (['float32'], shape: `[L_hid, H]`); `w_out` (['float32'], shape: `[1, H]`); `b_out` (['float32'], shape: `[1]`)
  * **输出（Outputs）**：`energy_density` (['float32'], shape: `[N_dom, 1]`); `contact_residual` (['float32'], shape: `[N_con, 1]`); `interface_residual` (['float32'], shape: `[N_if, 2]`); `total_loss` (['float32'], shape: `[1]`)
  * **属性（Attrs）**：`beta_contact` (default=`10.0`); `beta_if` (default=`10.0`); `activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
