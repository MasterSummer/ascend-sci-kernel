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
