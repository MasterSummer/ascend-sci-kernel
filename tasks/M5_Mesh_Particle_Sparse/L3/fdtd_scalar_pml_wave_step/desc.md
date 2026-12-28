# `M5-L3-06`: `fdtd_scalar_pml_wave_step`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`
- **来源模型与代表工作**：`ar4/deepwave` (*Richardson, 2023*; `deepwave` commit `9b4e62cf80e880dcd000b625abcb4703df256734`)

## 数学定义

在二维声波标量波动方程（全波形反演 FWI / 地震正演）中，给定波速场 $v \in \mathbb{R}^{n_y \times n_x}$、批量炮集当前与上一时刻波场 $u^n, u^{n-1} \in \mathbb{R}^{B \times n_y \times n_x}$、CPML 吸收边界辅助场 $(\psi_y, \psi_x, \zeta_y, \zeta_x) \in \mathbb{R}^{B \times n_y \times n_x}$ 以及一维 CPML 剖面 $(a_y, b_y) \in \mathbb{R}^{n_y}$、$(a_x, b_x) \in \mathbb{R}^{n_x}$，在空间精度阶数 $\text{accuracy} \in \{2, 4, 6, 8\}$（重点覆盖 4 阶与 8 阶中心有限差分模板）与网格间距 $(\Delta y, \Delta x, \Delta t)$ 下，执行 $T = n_{\text{steps}}$ 步多步时间推进，含震源注入与检波器采样（与 `src/deepwave/scalar.py` `_forward_step` / `scalar_python` 及 `src/deepwave/_regular_grid.py` 逐行一致）：

1. **一维 CPML 导数剖面**：
   $$\frac{\partial b_y}{\partial y} = D_y^{(1)} b_y, \qquad \frac{\partial b_x}{\partial x} = D_x^{(1)} b_x$$
2. **每时间步 $t = 0, \dots, n_{\text{steps}} - 1$**：
   - **检波器采样**：$r[t, b, k] = u^n[b, \text{receivers\_i}[b, k]]$
   - **高阶有限差分与 CPML 坐标伸展算子**：
     $$g_y = D_y^{(1)} u^n, \qquad g_x = D_x^{(1)} u^n$$
     $$\tau_y = (1 + b_y)\, D_y^{(2)} u^n + \frac{\partial b_y}{\partial y}\, g_y + D_y^{(1)}(a_y \psi_y)$$
     $$\tau_x = (1 + b_x)\, D_x^{(2)} u^n + \frac{\partial b_x}{\partial x}\, g_x + D_x^{(1)}(a_x \psi_x)$$
     $$w = (1 + b_y)\,\tau_y + a_y \zeta_y + (1 + b_x)\,\tau_x + a_x \zeta_x$$
   - **时间步进与 CPML 辅助场更新**：
     $$u^{n+1} = v^2 \Delta t^2\, w + 2 u^n - u^{n-1}$$
     $$\psi_y^{n+1} = b_y g_y + a_y \psi_y^n, \quad \psi_x^{n+1} = b_x g_x + a_x \psi_x^n, \quad \zeta_y^{n+1} = b_y \tau_y + a_y \zeta_y^n, \quad \zeta_x^{n+1} = b_x \tau_x + a_x \zeta_x^n$$
   - **震源散射注入**：$u^{n+1}[b, \text{sources\_i}[b, s]] \mathrel{+}= \text{source\_amplitudes}[t, b, s]$

## 契约与物理性质
- **常值场零导数保持**：`diffy2`/`diffx2` 采用差分配对形式 $(u_{i+k} - u_i) + (u_{i-k} - u_i)$，严格保证常值波场二阶导数为 0。
- **无 PML 能量守恒 / CPML 吸收耗散**：当 $a = b = 0$ 时退化为标准高阶声波 FDTD；启用 CPML 剖面时边界反射波被指数衰减。
- **硬件优化提示**：空间 4/8 阶模板、CPML 辅助场更新与震源/检波器 gather/scatter 可融合为单片上分块（halo tiling）微核，大幅降低 6 个波场张量的 HBM 带宽压力。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L3-06` · `fdtd_scalar_pml_wave_step`（CANN 原型名：`FdtdScalarPmlWaveStep`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Geophysics;BioImaging;Acoustics` · 潜在服务套件：`General_AI4Sci;MindFlow` |
| **从哪来（代表论文 / 项目）** | Deepwave (Richardson, MIT, 30.8k PyPI/30d) — PyTorch 地震波 FWI 事实标准库（自带 python_backend 与 .cu 核） |
| **源模型与关联库 / Issues** | 源模型：`Deepwave (ar4/deepwave)` · 关联库/Issue：`ar4/deepwave (scalar.py / scalar.cu)` |
| **遴选理由** | 深度升级原有单步 Stencil：真实工业 FWI 多步推进+PML 边界，昇腾无 .cu 核面临 10-100x 加速空白 |
| **上游源码血统（Pinned SHA）** | 仓库：`ar4/deepwave` · Commit：`9b4e62cf80`（完整 SHA `9b4e62cf80e880dcd000b625abcb4703df256734`） · 源文件：`src/deepwave/scalar.py; src/deepwave/_regular_grid.py` · 符号：`_forward_step + scalar_python + diffy1/diffx1/diffy2/diffx2` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 8.882e-16`） |
| 开源仓库与活跃度 | `ar4/deepwave` · Stars: **396★** · 累计 Issue/PR: **139** · 最近提交: `2026-12-22` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **30,803** · OpenAlex 实测引用: **—**（年均 —）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`v` (['float32'], shape: `[ny, nx]`); `wfc` (['float32'], shape: `[B, ny, nx]`); `wfp` (['float32'], shape: `[B, ny, nx]`); `psi_y` (['float32'], shape: `[B, ny, nx]`); `psi_x` (['float32'], shape: `[B, ny, nx]`); `zeta_y` (['float32'], shape: `[B, ny, nx]`); `zeta_x` (['float32'], shape: `[B, ny, nx]`); `ay` (['float32'], shape: `[ny]`); `by` (['float32'], shape: `[ny]`); `ax` (['float32'], shape: `[nx]`); `bx` (['float32'], shape: `[nx]`); `source_amplitudes` (['float32'], shape: `[n_steps, B, n_sources]`); `sources_i` (['int64'], shape: `[B, n_sources]`); `receivers_i` (['int64'], shape: `[B, n_receivers]`)
  * **输出（Outputs）**：`wfc_out` (['float32'], shape: `[B, ny, nx]`); `wfp_out` (['float32'], shape: `[B, ny, nx]`); `psi_y_out` (['float32'], shape: `[B, ny, nx]`); `psi_x_out` (['float32'], shape: `[B, ny, nx]`); `zeta_y_out` (['float32'], shape: `[B, ny, nx]`); `zeta_x_out` (['float32'], shape: `[B, ny, nx]`); `receiver_amplitudes` (['float32'], shape: `[n_steps, B, n_receivers]`)
  * **属性（Attrs）**：`dy` (default=`4.0`); `dx` (default=`4.0`); `dt` (default=`0.001`); `accuracy` (default=`4`); `n_steps` (default=`8`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
