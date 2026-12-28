# `M2-L5-02`: `neural_ode_adjoint_rk4_step`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L5`（P2，硬核挑战 Batch2）
- **来源模型与代表工作**：Neural ODE (*Chen et al., NeurIPS 2018 Best Paper*)、`torchdiffeq`、SciML

## 数学定义

连续时间神经常微分方程（Neural ODE）的融合经典四阶 Runge-Kutta（RK4）前向积分与 $O(1)$ 显存**连续伴随敏感度（Continuous Adjoint Sensitivity）**反向积分算子。设自治动力学向量场为两层光滑网络：

$$
\frac{dz}{dt} = f_\theta(z) = W_2\,\sigma(W_1 z + b_1) + b_2, \qquad z(t_0) = z_0 \in \mathbb{R}^{B \times D}
$$

其中 $\theta = (W_1 \in \mathbb{R}^{H \times D}, b_1 \in \mathbb{R}^{H}, W_2 \in \mathbb{R}^{D \times H}, b_2 \in \mathbb{R}^{D})$，$\sigma \in \{\text{tanh}, \text{silu}, \text{sin}\}$：

1. **前向 RK4 积分**（步长 $h = \Delta t$，步数 $S = \text{steps}$，不保存任何中间轨迹状态）：
   $$
   z_{n+1} = z_n + \frac{h}{6}(k_1 + 2 k_2 + 2 k_3 + k_4) \implies z_1 = z(T) \in \mathbb{R}^{B \times D}
   $$
2. **$O(1)$ 显存连续伴随反向 RK4 积分**（给定终端梯度 $a(T) = \text{grad\_z1} = \frac{\partial \mathcal{L}}{\partial z(T)} \in \mathbb{R}^{B \times D}$，沿逆时间 $s = T - t \in [0, T]$ 同步积分增广伴随系统）：
   $$
   \frac{d\tilde{z}}{ds} = -f_\theta(\tilde{z}), \qquad
   \frac{d\tilde{a}}{ds} = \tilde{a}^\top \frac{\partial f_\theta(\tilde{z})}{\partial z}, \qquad
   \frac{d g_\theta}{ds} = \tilde{a}^\top \frac{\partial f_\theta(\tilde{z})}{\partial \theta}
   $$
   在终端 $s = T$ 得到关于初态的敏感度 $\text{grad\_z0} = \tilde{a}(T)$ 与关于全部向量场参数的连续伴随梯度 $(\text{grad\_w1}, \text{grad\_b1}, \text{grad\_w2}, \text{grad\_b2})$。

## 契约与优化提示
- 彻底消除长时域 ODE 展开数十至上百步的激活缓存显存爆炸问题（显存复杂度 $O(1)$ 而非 $O(\text{steps})$）。
- 伴随右端项中的 VJP（$a^\top \partial f / \partial z$ 与 $a^\top \partial f / \partial \theta$）完全通过显式矩阵乘与激活解析导数融合完成，无需任何 Autograd 建图。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L5-02` · `neural_ode_adjoint_rk4_step`（CANN 原型名：`NeuralOdeAdjointRk4Step`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L5`** · 优先级 `P2` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Implicit_Adjoint` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Chemistry;Fluid;Weather` · 潜在服务套件：`MindFlow;MindChemistry` |
| **从哪来（代表论文 / 项目）** | Neural ODE (Chen et al., NeurIPS 2018 Best Paper) — 用连续伴随法以 O(1) 显存反传长时域 ODE 梯度 |
| **源模型与关联库 / Issues** | 源模型：`Neural ODE, Differentiable Time-Stepping` · 关联库/Issue：`torchdiffeq, SciML` |
| **遴选理由** | 解决长时域ODE/PDE展开百步爆显存痛点, 考察伴随法自定义反向融合 |
| **上游源码血统（Pinned SHA）** | 仓库：`rtqichen/torchdiffeq` · Commit：`657943acef`（完整 SHA `657943acefa826ef04c025ebeb1ff5e9d60dc268`） · 源文件：`torchdiffeq/_impl/adjoint.py` · 符号：`OdeintAdjointMethod.backward (augmented_dynamics), rk4_step_func` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 5.551e-17`） |
| 开源仓库与活跃度 | `rtqichen/torchdiffeq` · Stars: **6,520★** · 累计 Issue/PR: **311** · 最近提交: `2025-04-04` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **968,209** · OpenAlex 实测引用: **9,052**（年均 1132/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`z0` (['float32'], shape: `[B, D]`); `grad_z1` (['float32'], shape: `[B, D]`); `w1` (['float32'], shape: `[H, D]`); `b1` (['float32'], shape: `[H]`); `w2` (['float32'], shape: `[D, H]`); `b2` (['float32'], shape: `[D]`)
  * **输出（Outputs）**：`z1` (['float32'], shape: `[B, D]`); `grad_z0` (['float32'], shape: `[B, D]`); `grad_w1` (['float32'], shape: `[H, D]`); `grad_b1` (['float32'], shape: `[H]`); `grad_w2` (['float32'], shape: `[D, H]`); `grad_b2` (['float32'], shape: `[D]`)
  * **属性（Attrs）**：`dt` (default=`0.05`); `steps` (default=`10`); `activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
