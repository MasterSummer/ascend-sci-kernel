# `M2-L4-01`: `pinn_navier_stokes_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、华为 `MindFlow`、SciKernelBench (*AI4Physics@ICML 2026*)、NVIDIA `PhysicsNeMo`

## 数学定义

完整 2D/3D 不可压缩非定常 Navier-Stokes 方程 PINN 物理残差算子。给定空间维度 $D \in \{2, 3\}$ 与耦合场网络 $f_\theta: \mathbb{R}^{D+1} \to \mathbb{R}^{D+1}$，输入批量时空配点 $X = [x_1, \dots, x_D, t] \in \mathbb{R}^{N \times (D+1)}$，输出速度矢量 $\mathbf{u} = (u_1, \dots, u_D)$ 与压力标量 $p$，并在运动粘性系数 $\nu > 0$（密度 $\rho = 1$）下同步计算动量残差与不可压缩连续性残差：

$$
r_{\text{cont}}(x, t) = \nabla \cdot \mathbf{u} = \sum_{d=0}^{D-1} \frac{\partial u_d}{\partial x_d} \in \mathbb{R}^{N \times 1}
$$

$$
r_{\text{mom}, i}(x, t) = \frac{\partial u_i}{\partial t} + \sum_{j=0}^{D-1} u_j \frac{\partial u_i}{\partial x_j} + \frac{\partial p}{\partial x_i} - \nu \sum_{j=0}^{D-1} \frac{\partial^2 u_i}{\partial x_j^2} \in \mathbb{R}^{N \times D}
$$

## 契约与优化提示
- 流体力学最具代表性的端到端强形式 PINN 残差标杆，集成了时间一阶导、压力梯度、速度全雅可比、非线性对流项、散度项与速度矢量拉普拉斯扩散项。
- 单 Pass 融合共享全部速度一阶导与网络激活缓存，避免反复反向遍历计算图；支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。
