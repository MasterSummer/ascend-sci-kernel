# `M2-L3-04`: `symmetric_gradient_matrix_divergence`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：TorchPhysics、SciKernelBench (*AI4Physics@ICML 2026*)、Linear/Hyper-Elasticity PINNs

## 数学定义

连续介质力学与线弹性固体力学核心张量微分算子。给定 $D$ 维位移场网络 $u_\theta: \mathbb{R}^D \to \mathbb{R}^D$（$D \in \{2, 3\}$）及拉梅弹性常数 $\lambda, \mu$，对批量空间坐标 $X \in \mathbb{R}^{N \times D}$ 同步计算：

1. **对称应变张量（Symmetric Gradient）**：
$$
\varepsilon(u) = \frac{1}{2}\left(\nabla u + (\nabla u)^\top\right) \in \mathbb{R}^{N \times D \times D}
$$

2. **胡克定律应力张量（Cauchy Stress）**：
$$
\sigma(u) = \lambda \operatorname{tr}(\varepsilon)\, I_D + 2\mu\, \varepsilon(u) \in \mathbb{R}^{N \times D \times D}
$$

3. **应力张量散度（Matrix Divergence，弹性静力平衡项）**：
$$
(\nabla \cdot \sigma)_i = \sum_{j=0}^{D-1} \frac{\partial \sigma_{ij}}{\partial x_j} = \mu \Delta u_i + (\lambda + \mu)\frac{\partial (\nabla \cdot u)}{\partial x_i} \in \mathbb{R}^{N \times D}
$$

## 契约与优化提示
- 融合一阶对称梯度 $\varepsilon$ 与二阶张量散度 $\nabla \cdot \sigma$，利用 Navier-Cauchy 恒等式可大幅减少二阶反向求导图开销。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。
