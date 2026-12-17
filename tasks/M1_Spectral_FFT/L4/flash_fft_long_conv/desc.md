# `M1-L4-01`: `flash_fft_long_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`Evo 2` (*Arc Institute / NVIDIA, Nature 2026*)、`FlashFFTConv` (*Fu et al., ICLR 2024*)、`HyenaDNA`、`StripedHyena2`、`VitaKernels`

## 数学定义

面向百万碱基 DNA 基因组大模型与超长物理时序的深度可分离因果长卷积（Causal Depthwise Long FFT Convolution），融合零填充线性因果卷积、可选频域稀疏截断（Frequency Sparsity）与直通跳跃连接（Feedthrough $D$）：

给定输入序列 $u \in \mathbb{R}^{B \times D \times L}$、逐通道因果卷积核 $k \in \mathbb{R}^{D \times L_k}$（$L_k \le L$）及直通权重 $d_{\text{skip}} \in \mathbb{R}^{D}$：

1. **零填充与 1D 实数 FFT**：取 $N_{\text{fft}} \ge L + L_k - 1$（默认取不小于 $L + L_k - 1$ 的最小 2 幂次），将 $u, k$ 零填充至 $N_{\text{fft}}$ 消除循环卷积混叠：
   $$
   \hat{U} = \operatorname{RFFT}(u, n=N_{\text{fft}}), \qquad \hat{K} = \operatorname{RFFT}(k, n=N_{\text{fft}})
   $$
2. **频域稀疏截断与复数逐点乘**：记 $N_f = \lfloor N_{\text{fft}}/2 \rfloor + 1$，保留前 $M_f = \max(1, \lceil N_f \cdot r_{\text{keep}} \rceil)$ 个低频分量（$r_{\text{keep}} = \text{freq\_keep\_ratio} \in (0, 1]$），其余高频置零，执行复数逐点乘（实虚部分解，无复数 GEMM）：
   $$
   \hat{Y}_{b, d, m} = \begin{cases} \hat{U}_{b, d, m} \cdot_{\mathbb{C}} \hat{K}_{d, m}, & m < M_f \\ 0, & m \ge M_f \end{cases}
   $$
3. **1D 逆实数 FFT、因果截断与跳跃连接**：
   $$
   \text{out}_{b, d, t} = \operatorname{IRFFT}(\hat{Y}, n=N_{\text{fft}})_{b, d, t} + d_{\text{skip}, d} \cdot u_{b, d, t}, \qquad t = 0, 1, \dots, L - 1
   $$
   当 $r_{\text{keep}} = 1.0$ 时，精确等价于时域因果线性卷积 $\sum_{j=0}^{\min(t, L_k-1)} k_{d, j}\, u_{b, d, t - j} + d_{\text{skip}, d}\, u_{b, d, t}$。

## 契约与优化提示
- **FlashFFTConv / 昇腾 Cube 融合核心**：将长度 $N_{\text{fft}}$（可达 $10^5 \sim 2 \times 10^6$）分解为 $N_1 \times N_2$（或 $N_1 \times N_2 \times N_3$）Bailey 矩阵乘映射至 Cube / TensorCore，在片上融合正向 FFT、频域稀疏乘与逆向 IFFT，避免长频谱反复写回 HBM。
- 支持 `float32` 与 `bfloat16`（BF16 输入时 FFT 在 FP32 累加后回写 BF16）。
- 需支持对 `u`、`k`、`d_skip` 的反向梯度计算。
