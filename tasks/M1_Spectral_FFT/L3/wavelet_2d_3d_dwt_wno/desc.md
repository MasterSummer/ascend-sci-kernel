# `M1-L3-07`: `wavelet_2d_3d_dwt_wno`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Wavelet Neural Operator (`WNO`, *Tripura & Chakraborty, 2022*)、`WDNO` (*ICLR 2025*)、`PyTorch Wavelets`、华为 `MindFlow`

## 数学定义

可微分多级 2D / 3D 离散小波变换（DWT）+ 最粗层子带通道混合 + 多级逆小波变换（IDWT）融合层，面向含激波、裂纹与非周期不连续边界的 PDE 神经算子建模（克服 FNO 全局周期傅里叶基的 Gibbs 振荡缺陷）。

给定输入空间场 $x \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$（2D）或 $\mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$（3D），正交尺度低通滤波器 $h_{\text{lo}} \in \mathbb{R}^{F}$（偶数长度 $F \ge 2$，如 Haar / db2 / db4 / sym4），对应 QMF 高通滤波器 $h_{\text{hi}}[n] = (-1)^n h_{\text{lo}}[F - 1 - n]$：

1. **$J$ 级可分离周期 DWT 分解**（`levels` $= J \ge 1$）：
   每级沿所有空间轴施加步长 2 的周期分析滤波器组 $(h_{\text{lo}}, h_{\text{hi}})$，将近似子带分解为 $2^d$ 个子带（2D 为 `LL, LH, HL, HH` 共 4 个；3D 共 8 个），并对近似子带递归分解至第 $J$ 级（空间尺寸缩小为 $1/2^J$）。
2. **第 $J$ 级子带空间局部化通道混合**：
   对第 $J$ 级的全部 $S = 2^d$ 个子带 $c^{(s)} \in \mathbb{R}^{B \times C_{\text{in}} \times \Omega_J}$，使用可学习子带权重 $W \in \mathbb{R}^{S \times C_{\text{in}} \times C_{\text{out}} \times \Omega_J}$ 做逐位置通道缩并：
   $$
   \tilde{c}^{(s)}_{b, o, \mathbf{p}} = \sum_{i=0}^{C_{\text{in}}-1} c^{(s)}_{b, i, \mathbf{p}}\, W_{s, i, o, \mathbf{p}}
   $$
   其余较细层（$1 \le \ell < J$）的高频细节子带置零（等价于多分辨率小波低通截断）。
3. **$J$ 级可分离周期 IDWT 重构**：
   沿所有空间轴逐级施加与周期分析算子严格共轭转置的合成滤波器组，重构输出物理场 $\text{out} \in \mathbb{R}^{B \times C_{\text{out}} \times H \times W}$（或 $\mathbb{R}^{B \times C_{\text{out}} \times D \times H \times W}$）。

## 契约与优化提示
- 各空间维度须能被 $2^{\text{levels}}$ 整除；滤波器长度 $F \ge 2$ 为偶数且满足正交完全重构条件。
- **融合优化要点**：分离式 `PyTorch Wavelets` 每级均产生多张子带中间张量反复读写 HBM；将同级多轴卷积下采样、最粗层通道 GEMM 与多级上采样合成在片上融合可显著降低带宽开销。
- 需支持对 `x`、`h_lo`、`w` 的端到端可微梯度。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-07` · `wavelet_2d_3d_dwt_wno`（CANN 原型名：`Wavelet2d3dDwtWno`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Astronomy;GeneralPDE` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | Wavelet Neural Operator / WNO (Tripura & Chakraborty, 2022) & WDNO (ICLR 2025) — 用局部化小波克服 FNO 周期性缺陷 |
| **源模型与关联库 / Issues** | 源模型：`Wavelet Neural Operator (WNO), Seismic/Astro Imaging` · 关联库/Issue：`PyTorch Wavelets, WNO` |
| **遴选理由** | 针对含激波/不连续边界PDE(FNO周期假设失效)的主流替代神经算子 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `PyTorch Wavelets, WNO`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, C_in, H, W] or [B, C_in, D, H, W]`); `h_lo` (['float32'], shape: `[F]`); `w` (['float32'], shape: `[2^d, C_in, C_out, *coarse_spatial]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, C_out, H, W] or [B, C_out, D, H, W]`)
  * **属性（Attrs）**：`levels` (default=`1`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
