# `M2-L5-03`: `sde_milstein_diffusion_step`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L5`（v1.1 上游源码锚定新增）
- **来源模型与代表工作**：Neural SDE (*Li et al., AISTATS 2020*; *Kidger et al., ICML 2021*)、`google-research/torchsde`（`torchsde/_core/methods/milstein.py`：`BaseMilstein`, `MilsteinIto`, `MilsteinStratonovich`）

## 数学定义

强一阶（Strong Order 1.0）多步对角噪声（Diagonal-Noise）随机微分方程 **Milstein 积分算子**，同时支持 **Itô** 与 **Stratonovich** 两种随机微积分解释。设状态向量 $y(t) \in \mathbb{R}^{B \times D}$，自治耦合两层 MLP 漂移项（Drift）与逐分量两层 MLP 对角扩散项（Diffusion）定义为：

$$
f_\theta(y) = W_{f2}\,\sigma(W_{f1} y + b_{f1}) + b_{f2} \in \mathbb{R}^{B \times D}
$$

$$
g_{\phi, i}(y_i) = \sum_{r=1}^{H_g} W_{g2}[i, r]\,\sigma\!\big(W_{g1}[i, r]\,y_i + b_{g1}[i, r]\big) + b_{g2}[i], \qquad
g'_{\phi, i}(y_i) = \frac{\partial g_{\phi, i}(y_i)}{\partial y_i} = \sum_{r=1}^{H_g} W_{g2}[i, r]\,W_{g1}[i, r]\,\sigma'\!\big(W_{g1}[i, r]\,y_i + b_{g1}[i, r]\big)
$$

其中 $\sigma \in \{\text{tanh}, \text{silu}, \text{sin}\}$。给定步长 $\Delta t$ 与预采样布朗增量序列 $\Delta W \in \mathbb{R}^{S \times B \times D}$，从初态 $y_0 \in \mathbb{R}^{B \times D}$ 执行 $S$ 步 Milstein 递推更新：

$$
v_n = \begin{cases}
(\Delta W_n)^2 - \Delta t, & \text{sde\_type} = \text{"ito"} \\
(\Delta W_n)^2, & \text{sde\_type} = \text{"stratonovich"}
\end{cases}
$$

$$
y_{n+1} = y_n + f_\theta(y_n)\,\Delta t + g_\phi(y_n) \odot \Delta W_n + \frac{1}{2}\,g_\phi(y_n) \odot g'_\phi(y_n) \odot v_n, \qquad n = 0, \dots, S-1
$$

最终输出终端状态 $y_{\text{final}} = y_S \in \mathbb{R}^{B \times D}$。

## 契约与优化提示
- 1:1 严格对齐 `google-research/torchsde` 的 `MilsteinIto` 与 `MilsteinStratonovich` 步进公式（解析 $g'$ 与上游 `torch.autograd.grad(g, y, grad_outputs=0.5 * v * g)` 在 FP64 下误差 $< 10^{-16}$）。
- 逐分量对角扩散 $g_i(y_i)$ 严格满足可交换对角噪声条件（无 Lévy 面积项），确保 Milstein 方案具备真实强 1.0 阶收敛性，且满足 Itô-Stratonovich 转换恒等式。
- **核心优化机会**：多步 SDE 展开中，可将每步的漂移 MLP、对角扩散前向及其解析导数 $g'(y)$、以及 Milstein 二阶随机修正项融合为单步或分段片上持久化 Kernel，消除高频小步长下大量中间激活与自动微分建图开销。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L5-03` · `sde_milstein_diffusion_step`（CANN 原型名：`SdeMilsteinDiffusionStep`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L5`** · 优先级 `P1` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`GeneralPDE;Chemistry;Physics` · 潜在服务套件：`General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | Scalable Gradients for SDEs / torchsde (Li et al., AISTATS 2020, 1.96M PyPI/30d, Google Research) |
| **源模型与关联库 / Issues** | 源模型：`torchsde, Neural SDE, Score-SDE` · 关联库/Issue：`google-research/torchsde` |
| **遴选理由** | 196万/月下载的随机微分方程基础设施，区别于确定性 Neural ODE，补齐随机物理演化 |
| **上游源码血统（Pinned SHA）** | 仓库：`google-research/torchsde` · Commit：`eb3a00e31c`（完整 SHA `eb3a00e31cbd56176270066ed2f62c394cf6acb7`） · 源文件：`torchsde/_core/methods/milstein.py` · 符号：`BaseMilstein.step, MilsteinIto, MilsteinStratonovich` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 2.220e-16`） |
| 开源仓库与活跃度 | `google-research/torchsde` · Stars: **1,726★** · 累计 Issue/PR: **162** · 最近提交: `2024-12-30` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **1,961,001** · OpenAlex 实测引用: **572**（年均 95/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`y0` (['float32'], shape: `[B, D]`); `dW` (['float32'], shape: `[S, B, D]`); `w_f1` (['float32'], shape: `[H_f, D]`); `b_f1` (['float32'], shape: `[H_f]`); `w_f2` (['float32'], shape: `[D, H_f]`); `b_f2` (['float32'], shape: `[D]`); `w_g1` (['float32'], shape: `[D, H_g]`); `b_g1` (['float32'], shape: `[D, H_g]`); `w_g2` (['float32'], shape: `[D, H_g]`); `b_g2` (['float32'], shape: `[D]`)
  * **输出（Outputs）**：`y_final` (['float32'], shape: `[B, D]`)
  * **属性（Attrs）**：`dt` (default=`0.01`); `sde_type` (default=`ito`); `activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
