# `M1-L4-04`: `vector_spherical_harmonic_transform`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`NVIDIA/torch-harmonics` (`RealVectorSHT` / `InverseRealVectorSHT`, `dlegpoly`)、`SFNO` (*Bonev et al., ICML 2023*)、华为 `MindEarth`

## 数学定义

与上游 `NVIDIA/torch-harmonics`（`torch_harmonics/sht.py` 中 `RealVectorSHT` / `InverseRealVectorSHT` 与 `legendre.py` 中无奇点 `dlegpoly`）逐行对齐的全球球面切向矢量场正逆矢量球面谐波变换。将切向矢量场 $\mathbf{v}(\theta, \phi) = (v_\theta, v_\phi) \in \mathbb{R}^{B \times C \times 2 \times \text{Lat} \times \text{Lon}}$ 分解为球型（Spheroidal $\hat{s}_\ell^m$）与环型（Toroidal $\hat{t}_\ell^m$）复数谱系数 $\in \mathbb{C}^{B \times C \times 2 \times L \times M}$（以实虚打包 `[..., 2]` 表示）。

上游采用无极点奇异性的递推导数表 $\text{dpct}[0] = \partial_\theta P_\ell^m(\cos\theta)$ 与 $\text{dpct}[1] = \frac{m}{\sin\theta} P_\ell^m(\cos\theta)$（通过 $P_{\ell+1}^{m\pm 1}$ 线性组合计算，在 $\theta \in \{0, \pi\}$ 处完全有限）：

1. **正向矢量 SHT**（`inverse = False`，`v_leg_weights` 形状 $[2, M, L, \text{Lat}]$ 与 `RealVectorSHT.weights` 一致：已乘入 $2\pi q_k / (\ell(\ell+1))$ 且 `w[1]` 取反号）：
   - 沿经度执行 `rfft(..., dim=-1, norm="forward")[..., :M]` 并对偶数 `Lon` 的 Nyquist 频点乘 $0.5$，转置使 `Lat` 连续；
   - 分别与 `w[0]`、`w[1]` 做纯实数纬度缩并得 $y_0 = (x_0, x_1)$、$y_1 = (z_0, z_1)$，按 `RealVectorSHT._analyze` 精确耦合：
     $$
     s_{\text{re}} = x_{0,\text{re}} - z_{1,\text{im}},\quad s_{\text{im}} = x_{0,\text{im}} + z_{1,\text{re}},\quad
     t_{\text{re}} = -z_{0,\text{im}} - x_{1,\text{re}},\quad t_{\text{im}} = z_{0,\text{re}} - x_{1,\text{im}}
     $$

2. **逆向矢量 IVSHT**（`inverse = True`，`v_leg_weights` 形状 $[2, M, \text{Lat}, L]$ 与 `InverseRealVectorSHT.dpct` 一致：无 $1/(\ell(\ell+1))$ 缩放且 `w[1]` 为正）：
   - 转置谱系数使 $L$ 连续，分别与 `w[0]`、`w[1]` 做纯实数阶数缩并得 $y_0 = (x_0, x_1)$、$y_1 = (z_0, z_1)$，执行相同 4 路实数耦合公式重构 $(\hat{v}_\theta, \hat{v}_\phi)$；
   - 对偶数 `nlon` 下保留的 Nyquist 频点乘 $2.0$，显式将 DC 与偶数 Nyquist 虚部置零，零填充至 $\lfloor \text{nlon}/2 \rfloor + 1$ 后执行 `irfft(..., n=nlon, dim=-1, norm="forward")` 重构切向矢量场 $(v_\theta, v_\phi)$。

## 契约与优化提示
- 零阶单极子 $\ell = 0$ 无切向矢量谐波，`dpct[:, :, 0, :] = 0`；$\ell < m$ 三角区置零；正逆变换严格满足带限恒等还原与加权矢量 Parseval 定理（权重 $\ell(\ell+1)$）。
- **双通道耦合与昇腾 Cube 优化**：`v_leg_weights` 将缩并轴置于末维（stride-1），4 路实数缩并完全避免 `DT_COMPLEX64` BatchMatMul，兼容昇腾 CANN 8.3。
- 需支持正逆变换及对 `x`、`v_leg_weights` 的反向传播梯度。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L4-04` · `vector_spherical_harmonic_transform`（CANN 原型名：`VectorSphericalHarmonicTransform`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather;Fluid` · 潜在服务套件：`MindEarth` |
| **从哪来（代表论文 / 项目）** | SFNO (Bonev et al., ICML 2023) / NVIDIA torch-harmonics — 保持球面切向矢量场的旋转协变性 |
| **源模型与关联库 / Issues** | 源模型：`SFNO` · 关联库/Issue：`NVIDIA torch-harmonics` |
| **遴选理由** | 真实大气风场/海流为球面矢量场, 耦合双通道Legendre变换复杂度高于标量SHT |
| **上游源码血统（Pinned SHA）** | 仓库：`NVIDIA/torch-harmonics` · Commit：`4a1c0165b8`（完整 SHA `4a1c0165b8ea47bf6249306df32ff4cdfbd5e254`） · 源文件：`torch_harmonics/sht.py` · 符号：`RealVectorSHT.forward, InverseRealVectorSHT.forward, dlegpoly, legpoly` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 2.757e-12`） |
| 开源仓库与活跃度 | `NVIDIA/torch-harmonics` · Stars: **737★** · 累计 Issue/PR: **472** · 最近提交: `2026-12-16` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **82,651** · OpenAlex 实测引用: **527**（年均 176/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, C, 2, Lat, Lon] or [B, C, 2, L, M, 2]`); `v_leg_weights` (['float32'], shape: `[2, M, L, Lat] or [2, M, Lat, L]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, C, 2, L, M, 2] or [B, C, 2, Lat, Lon]`)
  * **属性（Attrs）**：`inverse` (default=`False`); `nlon` (default=`0`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
