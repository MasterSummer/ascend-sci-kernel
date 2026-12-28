# `M1-L3-10`: `differentiable_radon_fbp_ct`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`
- **来源模型与代表工作**：`deepinv/deepinv`（`deepinv/physics/tomography.py` 中 `Tomography.A` / `Tomography.fbp` 与 `deepinv/physics/functional/radon.py` 中 `Radon` / `RampFilter` / `IRadon`），医学与工业平行束计算机断层扫描（CT）可微物理正反演核心算子

## 数学定义

与上游 `deepinv/deepinv` 平行束 CT 算子（`Radon` 正向投影 + `RampFilter` 频域斜坡滤波 + `IRadon` 滤波反投影 FBP）逐行对齐的纯 PyTorch 可微实现。给定正方形图像批次 $x \in \mathbb{R}^{B \times C \times W \times W}$ 与扫描角度 $\theta \in \mathbb{R}^{A}$（单位：度）：

1. **几何预处理与平行束 Radon 正向投影**（`Radon.forward`）：
   - 若 `circle=False`：按对角线尺寸 $N_{\text{det}} = \lceil \sqrt{2}\,W \rceil$ 对图像四周做中心对齐零填充（`pad_before = (W + pad)//2 - W//2`）；
   - 若 `circle=True`：$N_{\text{det}} = W$，乘以内切圆掩码 $\mathbf{1}[u^2 + v^2 \le 1]$。
   - 对每个角度 $\theta_a$（弧度 $\alpha_a = \pi \theta_a / 180$）构造仿射旋转矩阵
     $$
     R(\alpha_a) = \begin{bmatrix} \cos\alpha_a & \sin\alpha_a & 0 \\ -\sin\alpha_a & \cos\alpha_a & 0 \end{bmatrix}
     $$
     经 `F.affine_grid(..., align_corners=True)` 与双线性 `F.grid_sample(..., align_corners=True)` 旋转图像后沿射线轴求和，得正弦图（Sinogram）$y \in \mathbb{R}^{B \times C \times N_{\text{det}} \times A}$。
2. **频域 Ramp（Ram-Lak）斜坡滤波**（`RampFilter.forward`）：
   - 沿探测器维零填充至 $P = \max\bigl(64,\; 2^{\lceil \log_2(2 N_{\text{det}}) \rceil}\bigr)$。
   - 构造 Ram-Lak 空域滤波核 $f \in \mathbb{R}^P$：$f[0] = 0.25$，$f[2k+1] = -1 / (\pi n_k)^2$（其余偶索引为 $0$），计算实对称频域滤波器 $H(\omega) = 2\operatorname{Re}\!\bigl(\operatorname{RFFT}(f)\bigr)$。
   - 经 1D `rfft`、频域实虚分别标量乘法与 `irfft` 裁剪回前 $N_{\text{det}}$ 点，得滤波正弦图 $\tilde{y} \in \mathbb{R}^{B \times C \times N_{\text{det}} \times A}$。
3. **滤波反投影（FBP）重构**（`IRadon.forward`）：
   - 在 $[-1, 1]^2$ 均匀网格 $(x_g, y_g)$ 上计算各角度投影坐标 $T_a = x_g \cos\alpha_a - y_g \sin\alpha_a$ 与归一化角度坐标 $X_a = \frac{2a}{A-1} - 1$（$A=1$ 时取 $0$），用 `F.grid_sample(..., align_corners=True)` 从 $\tilde{y}$ 采样并沿 $A$ 维求和。
   - 若 `circle=False`，裁回原尺寸 $W \times W$；若 `circle=True`，对圆外像素置零；随后乘以常数 $\frac{\pi}{2A}$。
   - 若 `fbp_interpolate_boundary=True` 且 `circle=False`（按 `Tomography.fbp`），裁去最外两圈像素后执行 `replicate` 边界填充以消除条纹伪影。

## 契约与优化提示
- 输入图像需为正方形（$H = W \ge 4$），扫描角度 $A \ge 2$；若 `fbp_interpolate_boundary=True` 且 `circle=False`，需满足 $W \ge 5$。
- 全链路仅使用批量 `F.affine_grid`、`F.grid_sample`、`torch.fft.rfft`/`irfft` 与实数运算，无复数矩阵乘，无原地修改，支持对 `x` 的端到端自动微分。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-10` · `differentiable_radon_fbp_ct`（CANN 原型名：`DifferentiableRadonFbpCt`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`BioImaging;Geophysics` · 潜在服务套件：`General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | DeepInverse (Tachella et al., JMLR/JOSS 2024-2025, 4.8k PyPI/30d, 1,554 issues) — PyTorch 成像逆问题事实标准库 |
| **源模型与关联库 / Issues** | 源模型：`DeepInverse (deepinv), FBPConvNet` · 关联库/Issue：`deepinv/deepinv, torch-radon` |
| **遴选理由** | 填补医学/工业 CT 断层成像空白，纯 PyTorch 极坐标旋转采样与频域 Ramp 滤波融合 |
| **上游源码血统（Pinned SHA）** | 仓库：`deepinv/deepinv` · Commit：`79efc850f3`（完整 SHA `79efc850f32a70867ce9ce80263876090ef160d3`） · 源文件：`deepinv/physics/tomography.py` · 符号：`Tomography.A, Tomography.fbp, Radon.forward, RampFilter.forward, IRadon.forward` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.998e-15`） |
| 开源仓库与活跃度 | `deepinv/deepinv` · Stars: **873★** · 累计 Issue/PR: **1,554** · 最近提交: `2026-12-18` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **4,757** · OpenAlex 实测引用: **93**（年均 93/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, C, W, W]`); `angles` (['float32'], shape: `[A]`)
  * **输出（Outputs）**：`sinogram` (['float32'], shape: `[B, C, N_det, A]`); `fbp_recon` (['float32'], shape: `[B, C, W, W]`)
  * **属性（Attrs）**：`circle` (default=`False`); `fbp_interpolate_boundary` (default=`False`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
