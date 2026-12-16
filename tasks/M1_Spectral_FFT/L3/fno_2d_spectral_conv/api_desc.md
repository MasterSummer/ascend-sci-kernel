# `M1-L3-04`: `fno_2d_spectral_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：FNO (*Li et al., ICLR 2021*)、TurboFNO (*SC 2025*)、NVIDIA `PhysicsNeMo`、华为 `MindFlow`

## 数学定义

2D 傅里叶神经算子（Fourier Neural Operator）的核心谱卷积层，将输入物理场 $u \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$ 变换至二维频域，仅保留左上角与左下角 $(M_1, M_2)$ 低频模式并与可学习复数权重张量做通道缩并，再经二维逆实数 FFT 回到物理空间：

1. 二维正交实数 FFT：$\hat{u} = \operatorname{RFFT2}_{\text{ortho}}(u) \in \mathbb{C}^{B \times C_{\text{in}} \times H \times (\lfloor W/2 \rfloor + 1)}$
2. 低频截断复数通道缩并（$W^{(1)}, W^{(2)} \in \mathbb{C}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2}$，输入以 `[..., 2]` 实虚部打包）：
   $$
   \hat{v}_{:, :, :M_1, :M_2} = \operatorname{einsum}(\text{bihw, iohw} \to \text{bohw},\; \hat{u}_{:, :, :M_1, :M_2}, W^{(1)})
   $$
   $$
   \hat{v}_{:, :, -M_1:, :M_2} = \operatorname{einsum}(\text{bihw, iohw} \to \text{bohw},\; \hat{u}_{:, :, -M_1:, :M_2}, W^{(2)})
   $$
   其余高频分量置 $0$。
3. 二维正交逆实数 FFT：$v = \operatorname{IRFFT2}_{\text{ortho}}(\hat{v}, s=(H, W)) \in \mathbb{R}^{B \times C_{\text{out}} \times H \times W}$。

## 契约与优化提示
- 满足 $2 M_1 \le H$ 且 $M_2 \le \lfloor W/2 \rfloor + 1$。
- **TurboFNO 融合优化核心**：标准 `cuFFT` 无内置截断导致大量丢弃的高频系数反复写回 HBM；将 FFT、截断 CGEMM、零填充与 IFFT 在片上缓存融合可显著削减全局访存。
- 需支持对 `x`、`w1`、`w2` 的反向梯度计算。
