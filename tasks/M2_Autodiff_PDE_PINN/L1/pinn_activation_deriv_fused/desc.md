# `M2-L1-01`: `pinn_activation_deriv_fused`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L1`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、SIREN (*NeurIPS 2020*)、华为 `MindFlow`

## 数学定义

对 PINN 最常用的光滑激活函数 $\sigma(x)$（`activation` $\in \{\text{tanh}, \text{sin}, \text{silu}\}$），在单次遍历输入张量 $x \in \mathbb{R}^{N \times H}$ 时**同步计算激活值及其一阶、二阶解析导数** $(y, y', y'')$：

1. **`tanh`**：
   $$y = \tanh(x), \quad y' = 1 - y^2, \quad y'' = -2 y (1 - y^2)$$
2. **`sin`（SIREN，带角频率 $\omega_0$，默认 $\omega_0 = 1.0$）**：
   $$y = \sin(\omega_0 x), \quad y' = \omega_0 \cos(\omega_0 x), \quad y'' = -\omega_0^2 \sin(\omega_0 x)$$
3. **`silu`（Swish，$s = \operatorname{sigmoid}(x)$）**：
   $$y = x s, \quad y' = s + x s (1 - s), \quad y'' = s(1 - s)\bigl(2 + x(1 - 2s)\bigr)$$

## 契约与优化提示
- PINN 二阶导融合 Kernel 的最底层积木：将 $(y, y', y'')$ 合并在寄存器中一次算出，避免重复读取 $x$ 与多次计算超越函数。
- 需支持 `y, dy, d2y` 对输入 `x` 的反向传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L1-01` · `pinn_activation_deriv_fused`（CANN 原型名：`PinnActivationDerivFused`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L1`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Electromagnetics;SolidMechanics;Heat;GeneralPDE` · 潜在服务套件：`MindFlow;MindElec` |
| **从哪来（代表论文 / 项目）** | SIREN (Sitzmann et al., NeurIPS 2020) & PINNs (Raissi et al., JCP 2019) — 光滑激活及一二阶导是 PINN 精度基石 |
| **源模型与关联库 / Issues** | 源模型：`Standard PINN, SIREN, PirateNet` · 关联库/Issue：`TorchPhysics, DeepXDE, MindFlow` |
| **遴选理由** | PINN高阶导融合的最底层积木, 一次访存同步输出激活值与一/二阶解析导, 极适合L1标杆 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `TorchPhysics, DeepXDE, MindFlow`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[N, H]`)
  * **输出（Outputs）**：`y` (['float32', 'bfloat16', 'float16'], shape: `[N, H]`); `dy` (['float32', 'bfloat16', 'float16'], shape: `[N, H]`); `d2y` (['float32', 'bfloat16', 'float16'], shape: `[N, H]`)
  * **属性（Attrs）**：`activation` (default=`tanh`); `omega0` (default=`1.0`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.0005`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
