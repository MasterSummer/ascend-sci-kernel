# `M1-L4-01`: `flash_fft_long_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`HazyResearch/flash-fft-conv` (`flashfftconv/conv.py`: `FlashFFTConv`, `FlashFFTConvFunc`, `GatedFlashFFTConvFunc`, *Fu et al., ICLR 2024*)、`Evo 2` (*Arc Institute / NVIDIA, Nature 2026*)、`HyenaDNA`、`StripedHyena2`

## 数学定义

与上游 `HazyResearch/flash-fft-conv`（`flashfftconv/conv.py` 中 `FlashFFTConv.forward(u, k, pregate, postgate)` 的无门控 `FlashFFTConvFunc` 与融合前后门控 `GatedFlashFFTConvFunc` 路径）精确等价的因果深度可分离长 FFT 卷积算子。

给定输入序列 $u \in \mathbb{R}^{B \times H \times L}$、逐通道因果卷积核 $k \in \mathbb{R}^{H \times L_k}$（$L_k \le L$）及前后门控张量 $\text{pregate}, \text{postgate} \in \mathbb{R}^{B \times H \times L}$：

1. **融合输入门控（`gated=True` 时）**：
   $$
   u_{\text{in}} = \begin{cases} u \odot \text{pregate}, & \text{gated} = \text{True} \\ u, & \text{gated} = \text{False} \end{cases}
   $$
2. **零填充 1D 实数 FFT 与频域逐点复数乘**：取 $N_{\text{fft}} \ge L + L_k - 1$（`fft_size == 0` 时取不小于 $L + L_k - 1$ 的最小 2 幂次，对应 `FlashFFTConv(seqlen=N_fft)`），对 $u_{\text{in}}$ 与 $k$ 零填充至 $N_{\text{fft}}$ 消除循环混叠：
   $$
   \hat{U} = \operatorname{RFFT}(u_{\text{in}}, n=N_{\text{fft}}), \qquad \hat{K} = \operatorname{RFFT}(k, n=N_{\text{fft}}), \qquad \hat{Y}_{b, h, m} = \hat{U}_{b, h, m} \cdot_{\mathbb{C}} \hat{K}_{h, m}
   $$
   数学上精确等价于 `flashfftconv/conv.py` 中的多因子 Monarch DFT/IDFT 分解（`fft_matrix`, `compute_twiddle_factors_fft`, `monarch_outer_dft/idft`）。
3. **1D 逆实数 FFT、因果裁剪与融合输出门控**：
   $$
   y_{b, h, t} = \operatorname{IRFFT}(\hat{Y}, n=N_{\text{fft}})_{b, h, t}, \qquad t = 0, 1, \dots, L - 1
   $$
   $$
   \text{out} = \begin{cases} y \odot \text{postgate}, & \text{gated} = \text{True} \\ y, & \text{gated} = \text{False} \end{cases}
   $$

## 契约与优化提示
- **FlashFFTConv / 昇腾 Cube 融合核心**：将长度 $N_{\text{fft}}$（$256 \sim 2 \times 10^6$）分解为 $N_1 \times N_2$ 或 $N_1 \times N_2 \times N_3$ Monarch 矩阵乘映射至 Cube / TensorCore，在片上融合 `pregate`、正向 FFT、频域乘、逆向 IFFT 与 `postgate`，彻底消除超长序列的 HBM 往返读写。
- 频域复数乘显式展开为实虚部运算（无复数 GEMM），100% 兼容昇腾 CANN 8.3。
- 支持 `float32` 与 `bfloat16`（BF16 输入时 FFT 在 FP32 累加后回写 BF16），需支持对 `u`、`k`、`pregate`、`postgate` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L4-01` · `flash_fft_long_conv`（CANN 原型名：`FlashFftLongConv`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Cube_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Genomics;Weather` · 潜在服务套件：`CANN_ops-fft;MindSPONGE` |
| **从哪来（代表论文 / 项目）** | Evo 2 (Arc Institute / NVIDIA, Nature 2026) & FlashFFTConv (ICLR 2024) — 支撑 1M–4M 碱基单核苷酸分辨率基因组大模型 |
| **源模型与关联库 / Issues** | 源模型：`Evo 2, HyenaDNA, StripedHyena2` · 关联库/Issue：`FlashFFTConv, VitaKernels` |
| **遴选理由** | 基因组大模型突破百万碱基上下文的核心发动机, 矩阵分解FFT天然适配昇腾Cube |
| **上游源码血统（Pinned SHA）** | 仓库：`HazyResearch/flash-fft-conv` · Commit：`b877102871`（完整 SHA `b8771028717f46d5b22cbb8e12833f35033d621b`） · 源文件：`flashfftconv/conv.py` · 符号：`FlashFFTConv.forward, FlashFFTConvFunc, GatedFlashFFTConvFunc, monarch_outer_dft, monarch_outer_idft` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.563e-13`） |
| 开源仓库与活跃度 | `HazyResearch/flash-fft-conv` · Stars: **362★** · 累计 Issue/PR: **34** · 最近提交: `2024-12-28` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **70**（年均 35/年）· 验活分级: **`T3_Niche`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`u` (['float32', 'bfloat16'], shape: `[B, H, L]`); `k` (['float32', 'bfloat16'], shape: `[H, L_k]`); `pregate` (['float32', 'bfloat16'], shape: `[B, H, L]`); `postgate` (['float32', 'bfloat16'], shape: `[B, H, L]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16'], shape: `[B, H, L]`)
  * **属性（Attrs）**：`fft_size` (default=`0`); `gated` (default=`True`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
