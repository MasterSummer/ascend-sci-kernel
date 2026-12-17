# `M1-L3-06`: `afno_block_diag_spectral_mlp`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`AFNO` (*Guibas et al., ICLR 2022*)、`FourCastNet` (*Pathak et al., 2022*)、ORNL `DeepKernelBench`、华为 `MindEarth`

## 数学定义

自适应傅里叶神经算子（Adaptive Fourier Neural Operator, AFNO-2D）的核心频域 Token 混合层。输入特征场 $x \in \mathbb{R}^{B \times H \times W \times C}$（通道 $C = K \cdot D_b$ 划分为 $K$ 个独立对角块，每块通道数 $D_b$），经二维正交实数 FFT 进入频域后，执行共享权重的块对角双层复数 MLP 与软阈值稀疏收缩，最后逆 FFT 返回物理空间并叠加残差：

1. **2D 正交实数 FFT 与块重排**：
   $$
   \hat{x} = \operatorname{RFFT2}_{\text{ortho}}(x, \text{dim}=(1, 2)) \in \mathbb{C}^{B \times H \times W_f \times K \times D_b}, \qquad W_f = \lfloor W/2 \rfloor + 1
   $$
   保留低频模式数 $M_w = \max(1, \operatorname{round}(W_f \cdot f_{\text{hard}}))$，超出截断的频点置零。
2. **块对角复数双层 MLP**（权重 $W_1 \in \mathbb{C}^{K \times D_b \times D_h},\; b_1 \in \mathbb{C}^{K \times D_h},\; W_2 \in \mathbb{C}^{K \times D_h \times D_b},\; b_2 \in \mathbb{C}^{K \times D_b}$，均采用 `[..., 2]` 实虚打包）：
   $$
   h = \operatorname{CReLU}\!\bigl(\hat{x} \odot_{\text{blk}} W_1 + b_1\bigr), \qquad \hat{y} = h \odot_{\text{blk}} W_2 + b_2
   $$
   其中 $\operatorname{CReLU}(a + ib) = \operatorname{ReLU}(a) + i\,\operatorname{ReLU}(b)$。
3. **软阈值稀疏收缩（Soft-Thresholding Shrinkage）**：
   $$
   \tilde{y} = S_\lambda(\hat{y}), \qquad S_\lambda(z) = \operatorname{sign}(z) \max(|z| - \lambda, 0)
   $$
   对实部与虚部分别施加 $\lambda = \text{sparsity\_threshold}$ 的软阈值收缩。
4. **2D 正交逆实数 FFT 与残差连接**：
   $$
   \text{out} = \operatorname{IRFFT2}_{\text{ortho}}(\tilde{y}, s=(H, W), \text{dim}=(1, 2)) + \mathbb{I}[\text{residual}] \cdot x
   $$

## 契约与优化提示
- 输入布局采用 FourCastNet 标准 `[B, H, W, C]`，确保通道块维度 `[K, D_b]` 内存连续，便于块对角 GEMM 映射至昇腾 Cube。
- 复数线性层全部拆分为 4 次实数 GEMM（`torch.einsum`），100% 兼容昇腾 CANN 8.3（无 `DT_COMPLEX64` BatchMatMul 依赖）。
- 支持 `float32` / `bfloat16` / `float16`（低精度输入时 FFT 在 FP32 累加后回写目标精度）。
