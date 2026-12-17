# `M2-L3-10`: `normal_derivative_boundary`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：TorchPhysics、SciKernelBench (*AI4Physics@ICML 2026*)、Neumann / Robin Boundary PINNs

## 数学定义

物理边值问题（热流 Neumann 边界、固体表面载荷、声学阻抗 Robin 边界）法向导数约束原语。给定标量场网络 $u_\theta: \mathbb{R}^{D_{\text{in}}} \to \mathbb{R}$、边界采样点 $X_{\text{bc}} \in \mathbb{R}^{N \times D_{\text{in}}}$、外法向单位矢量 $\hat{n} \in \mathbb{R}^{N \times D_{\text{in}}}$ 及 Robin 系数 $\alpha \ge 0$，通过单 Pass 前向方向导数（Forward JVP）同步计算边界场值 $u$ 与法向导数/Robin 算子：

$$
\mathcal{B}(u)(x_i) = \nabla_x u_\theta(x_i) \cdot \hat{n}(x_i) + \alpha\, u_\theta(x_i) \in \mathbb{R}^{N \times 1}
$$

当 $\alpha = 0$ 时退化为纯 Neumann 法向通量条件 $\frac{\partial u}{\partial n}$；当 $\alpha > 0$ 时对应 Robin 对流换热/阻抗边界条件。

## 契约与优化提示
- 通过沿网络各层同步前向传播 $(h^{(l)}, \dot{h}^{(l)})$（单次 Forward JVP），完全无需反向 Autograd 建图即可计算法向导数，且天然支持对网络参数 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的标准反向梯度传播。
