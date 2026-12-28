# `M2-L3-09`: `batched_spatial_gradient_jvp`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、SciKernelBench (*AI4Physics@ICML 2026*)、华为 `MindFlow`

## 数学定义

给定 $L$ 层全连接标量场网络 $u_\theta: \mathbb{R}^{D_{\text{in}}} \to \mathbb{R}$、批量空间坐标 $X \in \mathbb{R}^{N \times D_{\text{in}}}$ 及方向切向量 $V \in \mathbb{R}^{N \times D_{\text{in}}}$，单 Pass 融合计算标量场值 $u_\theta(X)$、**一阶空间梯度**与**方向导数（JVP）**：

$$
\nabla_x u_\theta(x_n) = \left(\frac{\partial u_\theta}{\partial x_{n, 0}}, \dots, \frac{\partial u_\theta}{\partial x_{n, D_{\text{in}}-1}}\right) \in \mathbb{R}^{N \times D_{\text{in}}}
$$

$$
\operatorname{JVP}(u_\theta, x_n, v_n) = v_n \cdot \nabla_x u_\theta(x_n) = \sum_{d=0}^{D_{\text{in}}-1} v_{n, d} \frac{\partial u_\theta(x_n)}{\partial x_{n, d}} \in \mathbb{R}^{N \times 1}
$$

## 契约与优化提示
- PINN 最基础的一阶物理导数原语（热通量、势能场保守力、一阶平流输运等）。
- 可通过解析前向/反向融合替代 PyTorch Autograd 建图，消除大量中间张量落盘。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L3-09` · `batched_spatial_gradient_jvp`（CANN 原型名：`BatchedSpatialGradientJvp`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Heat;GeneralPDE` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | PINNs (Raissi et al., JCP 2019) & SciKernelBench (AI4Physics@ICML 2026) — 最基础的一阶空间物理导数算子 |
| **源模型与关联库 / Issues** | 源模型：`PINNs, DeepXDE, TorchPhysics` · 关联库/Issue：`SciKernelBench (L1), MindFlow` |
| **遴选理由** | PINN一阶物理导数核心原语, 评估用解析/前向模式替代昂贵PyTorch Autograd建图的能力 |
| **上游源码血统（Pinned SHA）** | 仓库：`Qewton-Labs/torchphysics` · Commit：`fc22194196`（完整 SHA `fc2219419686ed717a3e2840c505012f65394ad6`） · 源文件：`src/torchphysics/utils/differentialoperators/differentialoperators.py` · 符号：`grad` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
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
  * **输入（Inputs）**：`x` (['float32'], shape: `[N, D_in]`); `v` (['float32'], shape: `[N, D_in]`); `w_in` (['float32'], shape: `[H, D_in]`); `b_in` (['float32'], shape: `[H]`); `w_hid` (['float32'], shape: `[L_hid, H, H]`); `b_hid` (['float32'], shape: `[L_hid, H]`); `w_out` (['float32'], shape: `[1, H]`); `b_out` (['float32'], shape: `[1]`)
  * **输出（Outputs）**：`u` (['float32'], shape: `[N, 1]`); `grad_u` (['float32'], shape: `[N, D_in]`); `jvp` (['float32'], shape: `[N, 1]`)
  * **属性（Attrs）**：`activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
