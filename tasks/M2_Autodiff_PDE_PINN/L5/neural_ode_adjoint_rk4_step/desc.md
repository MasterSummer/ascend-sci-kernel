# `M2-L5-02`: `neural_ode_adjoint_rk4_step`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L5`（P2，硬核挑战 Batch2）
- **来源模型与代表工作**：Neural ODE (*Chen et al., NeurIPS 2018 Best Paper*)、`torchdiffeq`、SciML

## 数学定义

连续时间神经常微分方程（Neural ODE）的融合经典四阶 Runge-Kutta（RK4）前向积分与 $O(1)$ 显存**连续伴随敏感度（Continuous Adjoint Sensitivity）**反向积分算子。设自治动力学向量场为两层光滑网络：

$$
\frac{dz}{dt} = f_\theta(z) = W_2\,\sigma(W_1 z + b_1) + b_2, \qquad z(t_0) = z_0 \in \mathbb{R}^{B \times D}
$$

其中 $\theta = (W_1 \in \mathbb{R}^{H \times D}, b_1 \in \mathbb{R}^{H}, W_2 \in \mathbb{R}^{D \times H}, b_2 \in \mathbb{R}^{D})$，$\sigma \in \{\text{tanh}, \text{silu}, \text{sin}\}$：

1. **前向 RK4 积分**（步长 $h = \Delta t$，步数 $S = \text{steps}$，不保存任何中间轨迹状态）：
   $$
   z_{n+1} = z_n + \frac{h}{6}(k_1 + 2 k_2 + 2 k_3 + k_4) \implies z_1 = z(T) \in \mathbb{R}^{B \times D}
   $$
2. **$O(1)$ 显存连续伴随反向 RK4 积分**（给定终端梯度 $a(T) = \text{grad\_z1} = \frac{\partial \mathcal{L}}{\partial z(T)} \in \mathbb{R}^{B \times D}$，沿逆时间 $s = T - t \in [0, T]$ 同步积分增广伴随系统）：
   $$
   \frac{d\tilde{z}}{ds} = -f_\theta(\tilde{z}), \qquad
   \frac{d\tilde{a}}{ds} = \tilde{a}^\top \frac{\partial f_\theta(\tilde{z})}{\partial z}, \qquad
   \frac{d g_\theta}{ds} = \tilde{a}^\top \frac{\partial f_\theta(\tilde{z})}{\partial \theta}
   $$
   在终端 $s = T$ 得到关于初态的敏感度 $\text{grad\_z0} = \tilde{a}(T)$ 与关于全部向量场参数的连续伴随梯度 $(\text{grad\_w1}, \text{grad\_b1}, \text{grad\_w2}, \text{grad\_b2})$。

## 契约与优化提示
- 彻底消除长时域 ODE 展开数十至上百步的激活缓存显存爆炸问题（显存复杂度 $O(1)$ 而非 $O(\text{steps})$）。
- 伴随右端项中的 VJP（$a^\top \partial f / \partial z$ 与 $a^\top \partial f / \partial \theta$）完全通过显式矩阵乘与激活解析导数融合完成，无需任何 Autograd 建图。
