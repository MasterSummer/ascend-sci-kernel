# `M1-L3-01`: `batched_rfft_irfft_2d_3d_mixed_radix`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`Metal-Sci` (*ICML DL4Code*)、`FNO` (*ICLR 2021*)、`gpu4pyscf` (*JCTC 2025*)、`cuFFT`、华为 `CANN ops-fft`

## 数学定义

面向真实科学网格（如气象 $720 \times 1440$、分子模拟 PME $96^3 / 120^3 / 144^3$、3D 湍流与 DFT 网格）的通用 2D / 3D 批量混合基实数正逆 FFT（RFFT / IRFFT），利用实信号的共轭对称性将末维频谱压缩为 $W_f = \lfloor W/2 \rfloor + 1$，并采用实虚部打包布局 `[..., 2]`：

1. **正向多维 RFFT**（`inverse = False`，`ndim` $\in \{2, 3\}$）：
   - 2D：$x \in \mathbb{R}^{B \times H \times W} \mapsto \text{out} = \operatorname{view\_as\_real}(\operatorname{RFFT2}(x, \text{norm})) \in \mathbb{R}^{B \times H \times (\lfloor W/2 \rfloor + 1) \times 2}$
   - 3D：$x \in \mathbb{R}^{B \times D \times H \times W} \mapsto \text{out} = \operatorname{view\_as\_real}(\operatorname{RFFTN}(x, \text{dim}=(-3,-2,-1), \text{norm})) \in \mathbb{R}^{B \times D \times H \times (\lfloor W/2 \rfloor + 1) \times 2}$
2. **逆向多维 IRFFT**（`inverse = True`，`ndim` $\in \{2, 3\}$）：
   - 2D：$x \in \mathbb{R}^{B \times H \times W_f \times 2} \mapsto \text{out} = \operatorname{IRFFT2}(\operatorname{view\_as\_complex}(x), s=(H, W), \text{norm}) \in \mathbb{R}^{B \times H \times W}$
   - 3D：$x \in \mathbb{R}^{B \times D \times H \times W_f \times 2} \mapsto \text{out} = \operatorname{IRFFTN}(\operatorname{view\_as\_complex}(x), s=(D, H, W), \text{norm}) \in \mathbb{R}^{B \times D \times H \times W}$
   - 其中输出末维尺寸 $W = \text{last\_dim\_size}$（当 `last_dim_size == 0` 时默认取偶数重构 $W = 2(W_f - 1)$）。

## 契约与优化提示
- 混合基分解涵盖 $2^a 3^b 5^c 7^d$ 及任意素数/非对齐尺寸（如 $96, 120, 144, 181, 360, 720, 1440$）。
- **核心性能瓶颈**：多维 FFT 的跨轴转置与非连续访存占主要带宽开销；将各轴混合基 Stockham 蝶形与片上分块转置融合可大幅减少 HBM 往返。
- 需支持 `ortho` / `backward` / `forward` 归一化及反向传播梯度。
