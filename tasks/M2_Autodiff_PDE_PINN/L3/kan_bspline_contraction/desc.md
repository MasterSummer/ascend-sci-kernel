# `M2-L3-13`: `kan_bspline_contraction`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（v1.1 上游源码锚定新增）
- **来源模型与代表工作**：Kolmogorov-Arnold Networks (KAN) (*Liu et al., ICLR 2025 / arXiv:2404.19756*)、`KindXiaoming/pykan`（`kan/spline.py:B_batch, coef2curve` + `kan/KANLayer.py:KANLayer.forward`）

## 数学定义

Kolmogorov-Arnold 网络层（KANLayer）将每条输入-输出边上的标量激活函数参数化为**残差基础激活**与**$k$ 阶 B 样条线性组合**的加权掩码和。给定输入 $X \in \mathbb{R}^{B \times D_{\text{in}}}$、扩展节点网格 $T \in \mathbb{R}^{D_{\text{in}} \times (G + 2k + 1)}$、B 样条控制系数 $C \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}} \times (G + k)}$、基础缩放 $S_b \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$、样条缩放 $S_s \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$ 与稀疏掩码 $M \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$：

1. **Cox-de Boor 递推求值 B 样条基** $B_{i, m}^{(k)}(x) \in \mathbb{R}^{B \times D_{\text{in}} \times (G + k)}$：
   $$
   B_{i, m}^{(0)}(x) = \mathbb{I}\!\left(t_{i, m} \le x_{b, i} < t_{i, m+1}\right)
   $$
   $$
   B_{i, m}^{(r)}(x) = \frac{x_{b, i} - t_{i, m}}{t_{i, m+r} - t_{i, m}} B_{i, m}^{(r-1)}(x) + \frac{t_{i, m+r+1} - x_{b, i}}{t_{i, m+r+1} - t_{i, m+1}} B_{i, m+1}^{(r-1)}(x)
   $$
2. **样条曲线收缩（`coef2curve`）与残差加权掩码归约（`KANLayer.forward`）**：
   $$
   \text{spline}_{b, i, j} = \sum_{m=0}^{G+k-1} B_{i, m}^{(k)}(x_{b, i})\, C_{i, j, m}
   $$
   $$
   y_{b, j} = \sum_{i=0}^{D_{\text{in}}-1} M_{i, j} \left( S_{b, i, j}\,\phi_{\text{base}}(x_{b, i}) + S_{s, i, j}\,\text{spline}_{b, i, j} \right) \in \mathbb{R}^{B \times D_{\text{out}}}
   $$
   其中 $\phi_{\text{base}} \in \{\text{silu}, \text{tanh}, \text{identity}\}$。

## 契约与优化提示
- 逐行 1:1 对齐 `KindXiaoming/pykan` 的 `B_batch`（含退化节点 `nan_to_num` 保护）、`coef2curve` 与 `KANLayer.forward`。
- **核心痛点与优化机会**：原生 PyKAN 递推 `B_batch` 会产生 $k+1$ 次中间张量分配，且 `coef2curve` 与逐边加权会显式物化巨大的 $[B, D_{\text{in}}, D_{\text{out}}]$ 激活张量；在自定义 Kernel 中可利用 B 样条局部紧支集性质（每个 $x_{b,i}$ 至多激活 $k+1$ 个非零基函数）直接片上融合局部基求值、系数收缩与沿 $D_{\text{in}}$ 的归约，大幅降低访存与计算复杂度。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L3-13` · `kan_bspline_contraction`（CANN 原型名：`KanBsplineContraction`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`GeneralPDE;Physics;Fluid;Materials` · 潜在服务套件：`General_AI4Sci;MindFlow` |
| **从哪来（代表论文 / 项目）** | KAN: Kolmogorov-Arnold Networks (Liu et al., ICLR 2025, 5,270 cites, 16.4k★, 8.4k PyPI/30d) |
| **源模型与关联库 / Issues** | 源模型：`KAN, PIKAN, MultKAN` · 关联库/Issue：`KindXiaoming/pykan, NVIDIA/physicsnemo#494` |
| **遴选理由** | AI4Sci 爆款基础层，Eager PyTorch 因递推循环慢 10x，单核融合收益高达 5-10x |
| **上游源码血统（Pinned SHA）** | 仓库：`KindXiaoming/pykan` · Commit：`ecde4ec327`（完整 SHA `ecde4ec3274d3bef1ad737479cf126aed38ab530`） · 源文件：`kan/KANLayer.py` · 符号：`KANLayer.forward, B_batch, coef2curve` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `KindXiaoming/pykan` · Stars: **16,351★** · 累计 Issue/PR: **569** · 最近提交: `2025-01-19` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **8,374** · OpenAlex 实测引用: **5,270**（年均 5270/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, in_dim]`); `grid` (['float32'], shape: `[in_dim, M_grid]`); `coef` (['float32'], shape: `[in_dim, out_dim, N_coef]`); `scale_base` (['float32'], shape: `[in_dim, out_dim]`); `scale_sp` (['float32'], shape: `[in_dim, out_dim]`); `mask` (['float32'], shape: `[in_dim, out_dim]`)
  * **输出（Outputs）**：`y` (['float32'], shape: `[B, out_dim]`)
  * **属性（Attrs）**：`k` (default=`3`); `base_fun` (default=`silu`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
