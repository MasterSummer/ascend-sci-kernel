# `M1-L3-04`: `fno_2d_spectral_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`neuraloperator/neuraloperator` (`SpectralConv` 2D 路径, *Li et al., ICLR 2021*; *Kossaifi et al., TMLR 2024*)、TurboFNO (*SC 2025*)、NVIDIA `PhysicsNeMo`、华为 `MindFlow`

## 数学定义

与上游 `neuraloperator/neuraloperator`（`neuralop/layers/spectral_convolution.py` 中 `SpectralConv._forward_impl` 2D 稠密实数数据路径）逐行对齐的 2D 傅里叶神经算子谱卷积层。将输入物理场 $x \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$ 变换至二维频域，经 `fftshift` 居中后仅保留中心 $M_1 \times M_2$ 低频模式并与单张量复数权重做通道缩并，再经 `ifftshift`、显式 Hermitian 对称逆 FFT 与通道偏置返回物理空间：

1. **2D 实数 FFT 与中心频移**（默认 `fft_norm="forward"`）：
   $$
   \hat{x} = \operatorname{fftshift}_{H}\!\bigl(\operatorname{RFFTN}(x, \text{dim}=(-2, -1), \text{norm}=\text{fft\_norm})\bigr) \in \mathbb{C}^{B \times C_{\text{in}} \times H \times (\lfloor W/2 \rfloor + 1)}
   $$
2. **单权重居中低频复数通道缩并**（`weight` $\in \mathbb{C}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2}$，以 `[..., 2]` 实虚打包；记 $c_H = \lfloor H/2 \rfloor$，切片 $S_H = [c_H - \lfloor M_1/2 \rfloor,\; c_H + \lfloor M_1/2 \rfloor + (M_1 \bmod 2))$，$S_W = [0, M_2)$）：
   $$
   \hat{y}_{:, :, S_H, S_W} = \operatorname{einsum}(\text{bihw, iohw} \to \text{bohw},\; \hat{x}_{:, :, S_H, S_W}, W)
   $$
   其余高频分量置 $0$，随后执行 $\hat{y} \leftarrow \operatorname{ifftshift}_H(\hat{y})$。
3. **显式 Hermitian 对称逆 FFT 与通道偏置**：
   - 当 `enforce_hermitian_symmetry=True`（默认）：先沿 $H$ 轴执行 `ifftn(dim=-2)`，显式将 $W$ 轴 0 频（及偶数 $W$ 时的 Nyquist 频）虚部置零，再沿 $W$ 轴执行 `irfft(n=W, dim=-1)`；
   - 否则直接执行 `irfftn(s=(H, W), dim=(-2, -1))`；
   - 最终叠加通道偏置 $\text{out} = y + \text{bias}_{1, :, 1, 1} \in \mathbb{R}^{B \times C_{\text{out}} \times H \times W}$。

## 契约与优化提示
- 满足 $1 \le M_1 \le H$ 且 $1 \le M_2 \le \lfloor W/2 \rfloor + 1$（上游 `n_modes=(m_h, m_w)` 对应 $M_1 = m_h,\; M_2 = \lfloor m_w/2 \rfloor + 1$）。
- **昇腾 CANN 8.3 适配**：复数通道缩并全部拆分为 4 次实数 GEMM（`torch.einsum`），避免 `DT_COMPLEX64` BatchMatMul 依赖；Hermitian 虚部置零采用非原地掩码，严格保持自动微分可导性。
- 需支持对 `x`、`weight`、`bias` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-04` · `fno_2d_spectral_conv`（CANN 原型名：`Fno2dSpectralConv`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/Complex64` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Weather;GeneralPDE` · 潜在服务套件：`MindFlow;MindEarth` |
| **从哪来（代表论文 / 项目）** | FNO (Li et al., ICLR 2021) & TurboFNO (SC 2025) — 标志性神经算子，SC 2025 提出片上融合 FFT-CGEMM-iFFT |
| **源模型与关联库 / Issues** | 源模型：`FNO, GINO, DeepONet-FNO` · 关联库/Issue：`neuraloperator, TurboFNO, PhysicsNeMo, DeepKernelBench` |
| **遴选理由** | 神经算子最广谱核心层, TurboFNO证明片上融合截断可彻底消除高频数据HBM往返 |
| **上游源码血统（Pinned SHA）** | 仓库：`neuraloperator/neuraloperator` · Commit：`a6648eeeb6`（完整 SHA `a6648eeeb60fe0837f2d7d021517a945a159a0c8`） · 源文件：`neuralop/layers/spectral_convolution.py` · 符号：`SpectralConv._forward_impl (2D dense real-data path, order=2)` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 3.331e-16`） |
| 开源仓库与活跃度 | `neuraloperator/neuraloperator` · Stars: **4,047★** · 累计 Issue/PR: **774** · 最近提交: `2026-10-17` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **10,081** · OpenAlex 实测引用: **7,534**（年均 1507/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, C_in, H, W]`); `weight` (['float32'], shape: `[C_in, C_out, M1, M2, 2]`); `bias` (['float32'], shape: `[C_out]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, C_out, H, W]`)
  * **属性（Attrs）**：`enforce_hermitian_symmetry` (default=`True`); `fft_norm` (default=`forward`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
