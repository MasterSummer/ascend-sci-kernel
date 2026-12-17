# `M1-L2-03`: `batched_fft_1d_small_shared`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L2`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`cuFFT`、华为 `CANN ops-fft`（Stockham NPU FFT）、`FNO`、`SFNO/SHT`、雷达/地震波信号处理

## 数学定义

面向片上高速缓存（Shared Memory / 昇腾 Unified Buffer）单 Pass 完成的小尺寸 2 幂次批量一维复数 FFT / IFFT，是多维谱变换与球面谐波变换的最小蝶形计算单元。输入与输出均采用实虚部打包布局 $X, Y \in \mathbb{R}^{B \times N \times 2}$（其中 $N = 2^k$ 为 2 的幂次，典型 $N \in [16, 2048]$）：

1. **正向复数 DFT**（`inverse = False`）：
   $$
   Y_{b, k} = s_{\text{fwd}} \sum_{n=0}^{N-1} X_{b, n}\, e^{-2\pi i k n / N}, \qquad k = 0, 1, \dots, N-1
   $$
2. **逆向复数 IDFT**（`inverse = True`）：
   $$
   Y_{b, n} = s_{\text{inv}} \sum_{k=0}^{N-1} X_{b, k}\, e^{+2\pi i k n / N}, \qquad n = 0, 1, \dots, N-1
   $$
3. **归一化模式**（`norm`）：
   - `ortho`：$s_{\text{fwd}} = s_{\text{inv}} = 1 / \sqrt{N}$（保持 Parseval 能量守恒 $\|Y\|_2 = \|X\|_2$）；
   - `backward`：$s_{\text{fwd}} = 1,\; s_{\text{inv}} = 1 / N$；
   - `forward`：$s_{\text{fwd}} = 1 / N,\; s_{\text{inv}} = 1$。

## 契约与优化提示
- 输入 `x` 形状为 `[B, N, 2]`（`float32`），最后一维 `[0]` 为实部、`[1]` 为虚部，避免 `DT_COMPLEX64` 接口依赖。
- **片上单 Pass 优化核心**：小尺寸 $N \le 1024$ 可完全驻留于 UB/SharedMem 中，通过 Radix-2 / Radix-4 / Radix-8 Stockham 自排序蝶形消除位逆序重排与 Bank Conflict，仅需 1 次 HBM 读与 1 次 HBM 写。
- 需支持对 `x` 的反向梯度计算（正向与逆向互为共轭转置）。
