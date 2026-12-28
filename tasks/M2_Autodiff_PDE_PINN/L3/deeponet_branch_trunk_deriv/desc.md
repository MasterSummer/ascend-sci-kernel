# `M2-L3-12`: `deeponet_branch_trunk_deriv`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（v1.1 上游源码锚定新增）
- **来源模型与代表工作**：DeepONet (*Lu et al., Nature Machine Intelligence 2021*)、Physics-Informed DeepONet (*Wang et al., Science Advances 2021*)、`lululxvi/deepxde`（`DeepONetCartesianProd`）

## 数学定义

给定笛卡尔积形式的深度算子网络（`DeepONetCartesianProd`），包含两层分支网络（Branch Net）编码输入函数传感器采样 $X_{\text{func}} \in \mathbb{R}^{B \times M}$ 与两层主干网络（Trunk Net）编码空间查询坐标 $X_{\text{loc}} \in \mathbb{R}^{N \times D}$：

$$
b(X_{\text{func}}) = W_{b2}\,\sigma(W_{b1} X_{\text{func}}^\top + b_{b1}) + b_{b2} \in \mathbb{R}^{B \times P}
$$

$$
t(X_{\text{loc}}) = \sigma\!\big(W_{t2}\,\sigma(W_{t1} X_{\text{loc}}^\top + b_{t1}) + b_{t2}\big) \in \mathbb{R}^{N \times P}
$$

其中 $\sigma \in \{\text{tanh}, \text{sin}\}$。分支-主干双线性收缩加输出偏置 $b_{\text{out}} \in \mathbb{R}^{1}$ 给出算子前向预测场 $u \in \mathbb{R}^{B \times N}$，同时计算关于主干空间坐标 $X_{\text{loc}}$ 的一阶空间梯度与二阶拉普拉斯算子：

$$
u_{b, n} = \sum_{p=1}^{P} b_{b, p}\, t_{n, p} + b_{\text{out}}
$$

$$
\left(\nabla_x u\right)_{b, n, d} = \frac{\partial u_{b, n}}{\partial x_{n, d}} = \sum_{p=1}^{P} b_{b, p}\,\frac{\partial t_{n, p}}{\partial x_{n, d}} \in \mathbb{R}^{B \times N \times D}
$$

$$
\left(\Delta_x u\right)_{b, n} = \sum_{d=1}^{D} \frac{\partial^2 u_{b, n}}{\partial x_{n, d}^2} = \sum_{p=1}^{P} b_{b, p}\,\Delta_x t_{n, p} \in \mathbb{R}^{B \times N}
$$

## 契约与优化提示
- 1:1 严格对齐 `lululxvi/deepxde` 中 `DeepONetCartesianProd.merge_branch_trunk` 的双线性收缩与偏置语义。
- **核心优化机会**：由于 $b(X_{\text{func}})$ 与空间坐标 $X_{\text{loc}}$ 无关，Physics-Informed DeepONet 的空间一阶与二阶导数可先沿 Trunk 维度解析求导 $\nabla_x t \in \mathbb{R}^{N \times P \times D}$ 与 $\Delta_x t \in \mathbb{R}^{N \times P}$，再与 $b \in \mathbb{R}^{B \times P}$ 做融合 GEMM/收缩，将自动微分开销从 $O(B \cdot D)$ 降低至与函数批大小 $B$ 无关。
- 除前向输出 `(u, du_dx, laplacian_u)` 外，参考实现在参数开启 `requires_grad=True` 时保持高阶计算图完整以支持端到端物理损失训练。
