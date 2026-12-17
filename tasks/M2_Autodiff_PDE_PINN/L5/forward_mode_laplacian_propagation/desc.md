# `M2-L5-01`: `forward_mode_laplacian_propagation`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L5`（P0，硬核挑战 Batch2）
- **来源模型与代表工作**：Forward Laplacian / `folx` (*Li et al., Nature Machine Intelligence 2024*)、DeepMind FermiNet / LapNet、高维 HJB / Black-Scholes PINNs

## 数学定义

破除高维拉普拉斯算子 $O(D_{\text{in}})$ 反向循环灾难的**前向拉普拉斯传播算法（Forward Laplacian Propagation）**。给定高维标量场网络 $u_\theta: \mathbb{R}^{D_{\text{in}}} \to \mathbb{R}$（$D_{\text{in}}$ 可达 16～128 维，如多电子量子波函数或高维 PDE）与批量坐标 $X \in \mathbb{R}^{B \times D_{\text{in}}}$，在**单次前向 Pass** 中同步沿网络各层精确传播三元组 $(h, J_h, \Delta h)$（其中 $J_h = \nabla_x h \in \mathbb{R}^{B \times C \times D_{\text{in}}}$，$\Delta h = \sum_d \partial_{x_d}^2 h \in \mathbb{R}^{B \times C}$）：

1. **线性层** $z = h W^\top + b$：
   - 首层（$l=0$）：$J_z = W_{\text{in}}$（沿批次广播），$\Delta z = 0$
   - 后续层（$l \ge 1$）：$J_z = W J_h$，$\Delta z = (\Delta h) W^\top$
2. **光滑逐元素激活层** $y = \sigma(z)$（$\sigma \in \{\text{tanh}, \text{sin}, \text{silu}\}$）：
   $$
   y = \sigma(z), \qquad
   J_y = \sigma'(z)_{[:,:,None]} \odot J_z, \qquad
   \Delta y = \sigma'(z) \odot \Delta z + \sigma''(z) \odot \sum_{d=0}^{D_{\text{in}}-1} (J_{z, :, :, d})^2
   $$
3. **输出层** $u = h W_{\text{out}}^\top + b_{\text{out}}$：同步输出标量值 $u \in \mathbb{R}^{B \times 1}$、完整空间梯度 $\nabla_x u \in \mathbb{R}^{B \times D_{\text{in}}}$ 与精确拉普拉斯 $\Delta_x u \in \mathbb{R}^{B \times 1}$。

## 契约与优化提示
- 彻底消除传统二阶 Autograd 的 $D_{\text{in}}$ 次反向求导循环，将高维拉普拉斯转化为规整的高算术强度 GEMM + 逐元素激活导数融合流水线，极度契合 Ascend Cube + Vector 协同计算。
- 天然支持通过常规一阶反向传播计算关于网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的训练梯度（无高阶图开销）。
