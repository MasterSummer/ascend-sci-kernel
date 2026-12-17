# `M1-L3-02`: `stockham_matrix_fft_tensorcore`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`FlashFFTConv` (*Fu et al., ICLR 2024*)、华为 `CANN ops-fft`、矩阵核加速长序列谱求解器

## 数学定义

通过 **Bailey 四步法 / Stockham 矩阵分解**将长度 $N = N_1 \cdot N_2$ 的一维复数 FFT 映射为两次小尺寸 DFT 矩阵乘法（Tensor Core / 昇腾 Cube 单元高效执行）与一次片上旋转因子（Twiddle）逐点乘法融合。记输入 $X \in \mathbb{C}^{B \times N}$（以实虚部打包 `[B, N, 2]` 表示），重排为二维矩阵 $X[b, n_1, n_2]$（索引 $n = n_1 N_2 + n_2$，$0 \le n_1 < N_1,\; 0 \le n_2 < N_2$）：

1. **列方向 DFT GEMM**（长度 $N_1$）：
   $$
   A[b, k_1, n_2] = \sum_{n_1=0}^{N_1 - 1} F_{N_1}[k_1, n_1]\, X[b, n_1, n_2], \qquad F_{N_1}[k_1, n_1] = e^{\mp 2\pi i k_1 n_1 / N_1}
   $$
2. **旋转因子逐点融合**（Twiddle Multiplication）：
   $$
   \tilde{A}[b, k_1, n_2] = A[b, k_1, n_2]\, e^{\mp 2\pi i k_1 n_2 / N}
   $$
3. **行方向 DFT GEMM**（长度 $N_2$）：
   $$
   C[b, k_1, k_2] = \sum_{n_2=0}^{N_2 - 1} \tilde{A}[b, k_1, n_2]\, F_{N_2}[n_2, k_2], \qquad F_{N_2}[n_2, k_2] = e^{\mp 2\pi i n_2 k_2 / N_2}
   $$
4. **转置重排与归一化**：
   $$
   Y[b, k_2 N_1 + k_1] = s \cdot C[b, k_1, k_2]
   $$
   其中正向取指数负号、逆向取指数正号；`norm="ortho"` 时 $s = 1/\sqrt{N}$。

## 契约与优化提示
- $N$ 须可被 $N_1$ 整除（当 `n1 == 0` 时自动选取不超过 $\sqrt{N}$ 的最大因数作为 $N_1$，使 $N_1 \approx N_2 \approx \sqrt{N}$）。
- **Cube / TensorCore 映射核心**：复数 DFT 矩阵乘分解为 4 次实数 GEMM，可直接调用昇腾 Cube 矩阵指令并支持 FP16 / BF16 输入（内部以 FP32 累加避免长序列精度漂移）。
- 需支持正向与逆向变换及对 `x` 的反向梯度计算。
