# `M2-L5-01`: `forward_mode_laplacian_propagation`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L5`（P0，硬核挑战 Batch2）
- **来源模型与代表工作**：Forward Laplacian / `folx` (*Li et al., Nature Machine Intelligence 2024*)、DeepMind FermiNet / LapNet、高维 HJB / Black-Scholes PINNs

## 数学定义

破除高维拉普拉斯算子 $O(D_{\text{in}})$ 反向循环灾难的**前向拉普拉斯传播算法（Forward Laplacian Propagation）**。给定高维标量场网络 $u_\theta: \mathbb{R}^{D_{\text{in}}} \to \mathbb{R}$（$D_{\text{in}}$ 可达 16～128 维，如多电子量子波函数或高维 PDE）与批量坐标 $X \in \mathbb{R}^{B \times D_{\text{in}}}$，在**单次前向 Pass** 中同步沿网络各层精确传播三元组 $(h, J_h, \Delta h)$（其中 $J_h = \nabla_x h \in \mathbb{R}^{B \times C \times D_{\text{in}}}$，$\Delta h = \sum_d \partial_{x_d}^2 h \in \mathbb{R}^{B \times C}$）：

1. **线性层** $z = h W^\top + b$：
   - 首层（$l=0$）：$J_z = W_{\text{in}}$（沿批次广播），$\Delta z = 0$
   - 后续层（$l \ge 1$）：$J_z = W J_h$，$\Delta z = (\Delta h) W^\top$
2. **光滑逐元素激活层** $y = \sigma(z)$（$\sigma \in \{\text{tanh}, \text{sin}, \text{silu}\}$）：
   $$
   y = \sigma(z), \qquad
   J_y = \sigma'(z)_{[:,:,None]} \odot J_z, \qquad
   \Delta y = \sigma'(z) \odot \Delta z + \sigma''(z) \odot \sum_{d=0}^{D_{\text{in}}-1} (J_{z, :, :, d})^2
   $$
3. **输出层** $u = h W_{\text{out}}^\top + b_{\text{out}}$：同步输出标量值 $u \in \mathbb{R}^{B \times 1}$、完整空间梯度 $\nabla_x u \in \mathbb{R}^{B \times D_{\text{in}}}$ 与精确拉普拉斯 $\Delta_x u \in \mathbb{R}^{B \times 1}$。

## 契约与优化提示
- 彻底消除传统二阶 Autograd 的 $D_{\text{in}}$ 次反向求导循环，将高维拉普拉斯转化为规整的高算术强度 GEMM + 逐元素激活导数融合流水线，极度契合 Ascend Cube + Vector 协同计算。
- 天然支持通过常规一阶反向传播计算关于网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的训练梯度（无高阶图开销）。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L5-01` · `forward_mode_laplacian_propagation`（CANN 原型名：`ForwardModeLaplacianPropagation`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L5`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Quantum;GeneralPDE` · 潜在服务套件：`MindChemistry;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | Forward Laplacian / folx (Li et al., Nature Machine Intelligence 2024) — 解决高维拉普拉斯 O(D) 维度灾难的里程碑算法 |
| **源模型与关联库 / Issues** | 源模型：`LapNet, FermiNet, High-dim PINNs` · 关联库/Issue：`folx, DeepMind FermiNet, pytorch#176077` |
| **遴选理由** | 超越SciKernelBench的L5王牌算子: 破除高维拉普拉斯O(D)反向循环灾难 |
| **上游源码血统（Pinned SHA）** | 仓库：`microsoft/folx` · Commit：`f4ac05202d`（完整 SHA `f4ac05202decf02df06463bee106434d6c9164ec`） · 源文件：`folx/ad.py` · 符号：`jacfwd, hessian` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 4.996e-16`） |
| 开源仓库与活跃度 | `microsoft/folx` · Stars: **112★** · 累计 Issue/PR: **59** · 最近提交: `2026-11-30` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **7,205** · OpenAlex 实测引用: **111**（年均 56/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, D_in]`); `w_in` (['float32'], shape: `[H, D_in]`); `b_in` (['float32'], shape: `[H]`); `w_hid` (['float32'], shape: `[L_hid, H, H]`); `b_hid` (['float32'], shape: `[L_hid, H]`); `w_out` (['float32'], shape: `[1, H]`); `b_out` (['float32'], shape: `[1]`)
  * **输出（Outputs）**：`u` (['float32'], shape: `[B, 1]`); `grad_u` (['float32'], shape: `[B, D_in]`); `lap_u` (['float32'], shape: `[B, 1]`)
  * **属性（Attrs）**：`activation` (default=`tanh`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
