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
