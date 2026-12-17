# `M2-L3-03`: `vector_convection_divergence`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：华为 `MindFlow`、SciKernelBench (*AI4Physics@ICML 2026*)、Navier-Stokes / Burgers PINNs

## 数学定义

给定 $D$ 维矢量速度场网络 $u_\theta: \mathbb{R}^D \to \mathbb{R}^D$（$D \in \{2, 3\}$），对批量空间坐标 $X \in \mathbb{R}^{N \times D}$ 同步计算速度场 $u_\theta(X) \in \mathbb{R}^{N \times D}$、**散度（不可压缩连续性项）**与**非线性对流项**：

$$
\nabla \cdot u(x) = \sum_{d=0}^{D-1} \frac{\partial u_d(x)}{\partial x_d} \in \mathbb{R}^{N \times 1}
$$

$$
\big[(u \cdot \nabla) u\big]_i(x) = \sum_{j=0}^{D-1} u_j(x) \frac{\partial u_i(x)}{\partial x_j} \in \mathbb{R}^{N \times D}
$$

## 契约与优化提示
- 散度 $\nabla \cdot u = \operatorname{tr}(J)$ 与对流项 $(u \cdot \nabla) u = J u$ 共享同一批量速度场雅可比 $J_{ij} = \partial u_i / \partial x_j$，单次融合求导即可完全复用。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。
