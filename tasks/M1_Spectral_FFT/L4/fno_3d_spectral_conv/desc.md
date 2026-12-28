# `M1-L4-03`: `fno_3d_spectral_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`neuraloperator/neuraloperator` (`SpectralConv` 3D 路径, *Li et al., ICLR 2021*; *Kossaifi et al., TMLR 2024*)、NVIDIA `PhysicsNeMo`、华为 `MindFlow`

## 数学定义

与上游 `neuraloperator/neuraloperator`（`neuralop/layers/spectral_convolution.py` 中 `SpectralConv._forward_impl` 3D 稠密实数数据路径）逐行对齐的 3D 傅里叶神经算子谱卷积层。将输入三维体积物理场 $x \in \mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$ 经三维实数 FFT 与 $(D, H)$ 轴 `fftshift` 居中后，与单张量三维复数权重执行居中低频通道缩并，再经 `ifftshift`、显式 Hermitian 对称逆 FFT 与通道偏置返回物理空间：

1. **3D 实数 FFT 与 $(D, H)$ 中心频移**（默认 `fft_norm="forward"`）：
   $$
   \hat{x} = \operatorname{fftshift}_{D, H}\!\bigl(\operatorname{RFFTN}(x, \text{dim}=(-3, -2, -1), \text{norm}=\text{fft\_norm})\bigr) \in \mathbb{C}^{B \times C_{\text{in}} \times D \times H \times (\lfloor W/2 \rfloor + 1)}
   $$
2. **单权重居中低频复数通道缩并**（`weight` $\in \mathbb{C}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2 \times M_3}$，以 `[..., 2]` 实虚打包；在 $D, H$ 轴以 $\lfloor D/2 \rfloor, \lfloor H/2 \rfloor$ 为中心截取 $M_1, M_2$ 模式，在 $W$ 轴截取前 $M_3$ 模式）：
   $$
   \hat{y}_{:, :, S_D, S_H, S_W} = \operatorname{einsum}(\text{bidhw, iodhw} \to \text{bodhw},\; \hat{x}_{:, :, S_D, S_H, S_W}, W)
   $$
   其余高频分量置 $0$，随后执行 $\hat{y} \leftarrow \operatorname{ifftshift}_{D, H}(\hat{y})$。
3. **显式 Hermitian 对称逆 FFT 与通道偏置**：
   - 当 `enforce_hermitian_symmetry=True`（默认）：先沿 $(D, H)$ 执行 `ifftn(s=(D, H), dim=(-3, -2))`，显式将 $W$ 轴 0 频与（偶数 $W$ 时）Nyquist 频虚部置零，再沿 $W$ 执行 `irfft(n=W, dim=-1)`；
   - 否则直接执行 `irfftn(s=(D, H, W), dim=(-3, -2, -1))`；
   - 叠加输出通道偏置 $\text{out} = y + \text{bias}_{1, :, 1, 1, 1} \in \mathbb{R}^{B \times C_{\text{out}} \times D \times H \times W}$。

## 契约与优化提示
- 满足 $1 \le M_1 \le D$、$1 \le M_2 \le H$ 且 $1 \le M_3 \le \lfloor W/2 \rfloor + 1$（上游 `n_modes=(m_d, m_h, m_w)` 对应 $M_1 = m_d,\; M_2 = m_h,\; M_3 = \lfloor m_w/2 \rfloor + 1$）。
- **3D 显存与昇腾 Cube 优化**：三维全频谱体积庞大且 90% 以上高频系数被截断抛弃；在片上融合截断变换与 4 次实数 GEMM 通道缩并（无 `DT_COMPLEX64` BatchMatMul），可显著削减 HBM 访存与峰值显存。
- 需支持对 `x`、`weight`、`bias` 的反向梯度计算。
