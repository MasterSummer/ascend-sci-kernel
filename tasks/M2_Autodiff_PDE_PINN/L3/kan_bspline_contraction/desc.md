# `M2-L3-13`: `kan_bspline_contraction`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（v1.1 上游源码锚定新增）
- **来源模型与代表工作**：Kolmogorov-Arnold Networks (KAN) (*Liu et al., ICLR 2025 / arXiv:2404.19756*)、`KindXiaoming/pykan`（`kan/spline.py:B_batch, coef2curve` + `kan/KANLayer.py:KANLayer.forward`）

## 数学定义

Kolmogorov-Arnold 网络层（KANLayer）将每条输入-输出边上的标量激活函数参数化为**残差基础激活**与**$k$ 阶 B 样条线性组合**的加权掩码和。给定输入 $X \in \mathbb{R}^{B \times D_{\text{in}}}$、扩展节点网格 $T \in \mathbb{R}^{D_{\text{in}} \times (G + 2k + 1)}$、B 样条控制系数 $C \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}} \times (G + k)}$、基础缩放 $S_b \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$、样条缩放 $S_s \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$ 与稀疏掩码 $M \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$：

1. **Cox-de Boor 递推求值 B 样条基** $B_{i, m}^{(k)}(x) \in \mathbb{R}^{B \times D_{\text{in}} \times (G + k)}$：
   $$
   B_{i, m}^{(0)}(x) = \mathbb{I}\!\left(t_{i, m} \le x_{b, i} < t_{i, m+1}\right)
   $$
   $$
   B_{i, m}^{(r)}(x) = \frac{x_{b, i} - t_{i, m}}{t_{i, m+r} - t_{i, m}} B_{i, m}^{(r-1)}(x) + \frac{t_{i, m+r+1} - x_{b, i}}{t_{i, m+r+1} - t_{i, m+1}} B_{i, m+1}^{(r-1)}(x)
   $$
2. **样条曲线收缩（`coef2curve`）与残差加权掩码归约（`KANLayer.forward`）**：
   $$
   \text{spline}_{b, i, j} = \sum_{m=0}^{G+k-1} B_{i, m}^{(k)}(x_{b, i})\, C_{i, j, m}
   $$
   $$
   y_{b, j} = \sum_{i=0}^{D_{\text{in}}-1} M_{i, j} \left( S_{b, i, j}\,\phi_{\text{base}}(x_{b, i}) + S_{s, i, j}\,\text{spline}_{b, i, j} \right) \in \mathbb{R}^{B \times D_{\text{out}}}
   $$
   其中 $\phi_{\text{base}} \in \{\text{silu}, \text{tanh}, \text{identity}\}$。

## 契约与优化提示
- 逐行 1:1 对齐 `KindXiaoming/pykan` 的 `B_batch`（含退化节点 `nan_to_num` 保护）、`coef2curve` 与 `KANLayer.forward`。
- **核心痛点与优化机会**：原生 PyKAN 递推 `B_batch` 会产生 $k+1$ 次中间张量分配，且 `coef2curve` 与逐边加权会显式物化巨大的 $[B, D_{\text{in}}, D_{\text{out}}]$ 激活张量；在自定义 Kernel 中可利用 B 样条局部紧支集性质（每个 $x_{b,i}$ 至多激活 $k+1$ 个非零基函数）直接片上融合局部基求值、系数收缩与沿 $D_{\text{in}}$ 的归约，大幅降低访存与计算复杂度。
