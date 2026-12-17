# `M1-L4-03`: `fno_3d_spectral_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`3D-FNO` (*Li et al., ICLR 2021*)、NVIDIA `PhysicsNeMo`、`neuraloperator`、华为 `MindFlow`

## 数学定义

3D 傅里叶神经算子（3D Fourier Neural Operator）核心谱卷积层，面向三维湍流演化、航空航天三维流场与三维弹性波代理模型。将输入三维体积物理场 $u \in \mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$ 经三维正交实数 FFT 变换至频域，仅保留 4 个低频卦限角块 $(M_1, M_2, M_3)$ 并与可学习复数权重张量执行通道缩并，再经三维正交逆实数 FFT 返回物理空间：

1. **3D 正交实数 FFT**：
   $$
   \hat{u} = \operatorname{RFFTN}_{\text{ortho}}(u, \text{dim}=(-3, -2, -1)) \in \mathbb{C}^{B \times C_{\text{in}} \times D \times H \times (\lfloor W/2 \rfloor + 1)}
   $$
2. **4 卦限低频截断复数通道缩并**（$W^{(1)}, W^{(2)}, W^{(3)}, W^{(4)} \in \mathbb{C}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2 \times M_3}$，以 `[..., 2]` 实虚打包）：
   $$
   \begin{aligned}
   \hat{v}_{:, :, :M_1, :M_2, :M_3}   &= \operatorname{einsum}(\text{bidhw, iodhw} \to \text{bodhw},\; \hat{u}_{:, :, :M_1, :M_2, :M_3}, W^{(1)}) \\
   \hat{v}_{:, :, -M_1:, :M_2, :M_3}  &= \operatorname{einsum}(\text{bidhw, iodhw} \to \text{bodhw},\; \hat{u}_{:, :, -M_1:, :M_2, :M_3}, W^{(2)}) \\
   \hat{v}_{:, :, :M_1, -M_2:, :M_3}  &= \operatorname{einsum}(\text{bidhw, iodhw} \to \text{bodhw},\; \hat{u}_{:, :, :M_1, -M_2:, :M_3}, W^{(3)}) \\
   \hat{v}_{:, :, -M_1:, -M_2:, :M_3} &= \operatorname{einsum}(\text{bidhw, iodhw} \to \text{bodhw},\; \hat{u}_{:, :, -M_1:, -M_2:, :M_3}, W^{(4)})
   \end{aligned}
   $$
   其余高频分量置 $0$。
3. **3D 正交逆实数 FFT**：
   $$
   v = \operatorname{IRFFTN}_{\text{ortho}}(\hat{v}, s=(D, H, W), \text{dim}=(-3, -2, -1)) \in \mathbb{R}^{B \times C_{\text{out}} \times D \times H \times W}
   $$

## 契约与优化提示
- 满足 $2 M_1 \le D$、$2 M_2 \le H$ 且 $M_3 \le \lfloor W/2 \rfloor + 1$。
- **3D 显存与融合瓶颈**：三维全频谱体积庞大且 90% 以上高频系数被截断抛弃；将 $W$ 轴 RFFT 截断至 $M_3$ 后再做 $H/D$ 轴部分变换，并在片上融合 4 卦限实数拆分 CGEMM（4 次实数 GEMM，无 `DT_COMPLEX64` BatchMatMul），可削减数倍 HBM 读写与显存峰值。
- 需支持对 `x` 与 `w1..w4` 的反向梯度计算。
