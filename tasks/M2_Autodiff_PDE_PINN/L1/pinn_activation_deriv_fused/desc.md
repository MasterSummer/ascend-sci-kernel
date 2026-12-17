# `M2-L1-01`: `pinn_activation_deriv_fused`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L1`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、SIREN (*NeurIPS 2020*)、华为 `MindFlow`

## 数学定义

对 PINN 最常用的光滑激活函数 $\sigma(x)$（`activation` $\in \{\text{tanh}, \text{sin}, \text{silu}\}$），在单次遍历输入张量 $x \in \mathbb{R}^{N \times H}$ 时**同步计算激活值及其一阶、二阶解析导数** $(y, y', y'')$：

1. **`tanh`**：
   $$y = \tanh(x), \quad y' = 1 - y^2, \quad y'' = -2 y (1 - y^2)$$
2. **`sin`（SIREN，带角频率 $\omega_0$，默认 $\omega_0 = 1.0$）**：
   $$y = \sin(\omega_0 x), \quad y' = \omega_0 \cos(\omega_0 x), \quad y'' = -\omega_0^2 \sin(\omega_0 x)$$
3. **`silu`（Swish，$s = \operatorname{sigmoid}(x)$）**：
   $$y = x s, \quad y' = s + x s (1 - s), \quad y'' = s(1 - s)\bigl(2 + x(1 - 2s)\bigr)$$

## 契约与优化提示
- PINN 二阶导融合 Kernel 的最底层积木：将 $(y, y', y'')$ 合并在寄存器中一次算出，避免重复读取 $x$ 与多次计算超越函数。
- 需支持 `y, dy, d2y` 对输入 `x` 的反向传播。
