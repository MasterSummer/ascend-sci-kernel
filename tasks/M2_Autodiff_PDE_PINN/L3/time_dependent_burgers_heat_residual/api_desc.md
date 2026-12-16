# `M2-L3-07`: `time_dependent_burgers_heat_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、SciKernelBench (*AI4Physics@ICML 2026*)、华为 `MindFlow`

## 数学定义

一维时变粘性 Burgers 方程（当非线性系数 $\alpha = 0$ 时退化为时变热传导方程）的 PINN 物理残差算子。给定标量场网络 $u_\theta(x, t): \mathbb{R}^2 \to \mathbb{R}$ 与批量时空采样点 $X = [x, t] \in \mathbb{R}^{N \times 2}$，同步计算场值 $u$ 与 PDE 残差 $r$:

$$
r(x, t) = \frac{\partial u}{\partial t} + \alpha\, u \frac{\partial u}{\partial x} - \nu \frac{\partial^2 u}{\partial x^2} \in \mathbb{R}^{N \times 1}
$$

其中 $\nu > 0$ 为运动粘性/热扩散系数（经典 Burgers 基准 $\nu = 0.01/\pi$），$\alpha \in \mathbb{R}$ 为对流非线性系数（`1.0` 对应粘性 Burgers，`0.0` 对应纯热传导方程）。

## 契约与优化提示
- 同时包含**时间一阶导 $\partial_t u$**、**空间一阶导 $\partial_x u$**、**非线性对流 $u\partial_x u$** 与 **空间二阶导 $\partial_{xx} u$**，是衔接单微分原语与完整 2D/3D Navier-Stokes 残差的最佳时变过渡题。
- 需支持对网络权重 `(w_i, b_i)` 的反向梯度计算。
