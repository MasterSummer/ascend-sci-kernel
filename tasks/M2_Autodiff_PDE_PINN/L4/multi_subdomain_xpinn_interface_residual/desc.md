# `M2-L4-05`: `multi_subdomain_xpinn_interface_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P1，硬核挑战 Batch2）
- **来源模型与代表工作**：XPINNs (*Jagtap & Karniadakis, CiCP 2020*)、SciKernelBench (*AI4Physics@ICML 2026*)、TorchPhysics

## 数学定义

面向复杂多区域/多材料几何与参数化 PDE 代理求解的扩展物理信息神经网络（XPINN）多子域残差与交界面通量连续性拼装算子。设计算域划分为 $S$ 个子域（$s \in \{0, \dots, S-1\}$），各子域拥有独立打包参数的条件场网络 $u_{\theta_s}(x, p): \mathbb{R}^{D_x + D_p} \to \mathbb{R}$（$x$ 为空间坐标，$p$ 为物理控制参数）及材料导热/扩散系数 $\kappa_s > 0$：

1. **各子域内部 PDE 残差**（批量配点 $X_{\text{int}} \in \mathbb{R}^{S \times N_{\text{int}} \times D_x}$，参数 $P_{\text{int}} \in \mathbb{R}^{S \times N_{\text{int}} \times D_p}$，源项 $F_{\text{int}} \in \mathbb{R}^{S \times N_{\text{int}} \times 1}$）：
   $$
   r_{\text{pde}}^{(s)}(x, p) = -\kappa_s \sum_{d=0}^{D_x-1} \frac{\partial^2 u_{\theta_s}(x, p)}{\partial x_d^2} - f_s(x, p) \in \mathbb{R}^{S \times N_{\text{int}} \times 1}
   $$
2. **子域交界面值连续与法向通量连续跳跃**（对每个交界面点 $i$ 及其相邻子域对 $(a_i, b_i) = \text{pair\_idx}[i]$ 与单位法向 $\hat{n}_i \in \mathbb{R}^{D_x}$）：
   $$
   r_{\text{val}, i} = u_{\theta_{a_i}}(x_i, p_i) - u_{\theta_{b_i}}(x_i, p_i) \in \mathbb{R}^{N_{\text{if}} \times 1}
   $$
   $$
   r_{\text{flux}, i} = \kappa_{a_i}\big(\nabla_x u_{\theta_{a_i}}(x_i, p_i) \cdot \hat{n}_i\big) - \kappa_{b_i}\big(\nabla_x u_{\theta_{b_i}}(x_i, p_i) \cdot \hat{n}_i\big) \in \mathbb{R}^{N_{\text{if}} \times 1}
   $$

## 契约与优化提示
- 同时融合多子域批量二阶空间拉普拉斯（对物理控制参数 $p$ 不求空间二阶导）与非规则子域对路由交界面通量拼接，还原真实工业多材料/分区 PINN 调度痛点。
- 交界面通量仅沿空间法向 $\hat{n}_i$ 求导，可利用单 Pass Forward JVP 避免反向求导开销；支持对全部子域打包权重的反向梯度传播。
