# `M2-L4-03`: `inverse_pinn_param_identification_step`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Hidden Fluid Mechanics (*Raissi et al., Science 2020*)、DeepXDE、SciKernelBench (*AI4Physics@ICML 2026*)、华为 `MindFlow`

## 数学定义

物理反问题（Inverse PINN 参数反演）联合残差与耦合梯度计算步。给定含待辨识未知物理参数 $\boldsymbol{\lambda}_{\text{phys}} = [\alpha, \nu] \in \mathbb{R}^{2}$（对流系数 $\alpha$ 与扩散/粘性系数 $\nu$）的 $D$ 维时变对流-扩散/Burgers 方程（$D \in \{1, 2\}$），在内部配点 $X_{\text{col}} = [x, t] \in \mathbb{R}^{N_{\text{col}} \times (D+1)}$ 与稀疏观测点 $(X_{\text{obs}}, u_{\text{obs}})$ 上同步计算：

1. **PDE 物理残差**：
   $$
   r_{\text{pde}}(x, t) = \frac{\partial u}{\partial t} + \alpha\, u \sum_{d=0}^{D-1}\frac{\partial u}{\partial x_d} - \nu \sum_{d=0}^{D-1}\frac{\partial^2 u}{\partial x_d^2} \in \mathbb{R}^{N_{\text{col}} \times 1}
   $$
2. **稀疏观测拟合残差与联合目标函数**：
   $$
   r_{\text{obs}} = u_\theta(X_{\text{obs}}) - u_{\text{obs}} \in \mathbb{R}^{N_{\text{obs}} \times 1}, \qquad
   \mathcal{L} = \lambda_{\text{pde}}\,\operatorname{mean}(r_{\text{pde}}^2) + \lambda_{\text{obs}}\,\operatorname{mean}(r_{\text{obs}}^2)
   $$
3. **耦合梯度输出**：单步同步输出关于待反演物理参数的梯度 $\nabla_{(\alpha, \nu)}\mathcal{L} \in \mathbb{R}^{2}$ 与网络输出层权重梯度 $\nabla_{W_{\text{out}}}\mathcal{L} \in \mathbb{R}^{1 \times H}$。

## 契约与优化提示
- 还原地震波速反演、流体粘性反推与无损探伤等真实科研反问题训练步，单次融合前向+高阶导+耦合参数梯度。
- 物理参数梯度 $\nabla_{(\alpha, \nu)}\mathcal{L}$ 可直接由 $r_{\text{pde}}$ 与对流/扩散项内积解析求得，无须额外高阶反向建图。
