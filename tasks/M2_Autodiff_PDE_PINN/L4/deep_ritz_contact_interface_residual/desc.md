# `M2-L4-02`: `deep_ritz_contact_interface_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Deep Ritz Method (*Weinan E & Yu, Commun. Math. Stat. 2018*)、SciKernelBench (*AI4Physics@ICML 2026*)、TorchPhysics

## 数学定义

变分能量泛函最小化（Deep Ritz）与非光滑单边接触不等式/界面跳跃约束融合算子。给定标量场网络 $u_\theta: \mathbb{R}^D \to \mathbb{R}$，在三类异构点集上同步计算：

1. **内部区域 Deep Ritz 变分能量密度**（$x \in \Omega$，刚度/扩散系数 $\kappa(x) > 0$，载荷源项 $f(x)$）：
   $$
   e_{\text{ritz}}(x) = \frac{1}{2}\kappa(x)\|\nabla u_\theta(x)\|_2^2 - f(x)\, u_\theta(x) \in \mathbb{R}^{N_{\text{dom}} \times 1}
   $$
2. **Signorini 单边接触不等式惩罚残差**（障碍物间隙 $u \ge g_{\text{obs}}$）：
   $$
   r_{\text{contact}}(x) = \max\big(0,\, g_{\text{obs}}(x) - u_\theta(x)\big) \in \mathbb{R}^{N_{\text{con}} \times 1}
   $$
3. **材料/区域界面值与法向通量跳跃残差**（单位法向 $\hat{n}$，目标值 $u_{\text{tgt}}$，目标通量 $q_{\text{tgt}}$）：
   $$
   r_{\text{if}}(x) = \big[\, u_\theta(x) - u_{\text{tgt}}(x),\; \nabla u_\theta(x)\cdot \hat{n}(x) - q_{\text{tgt}}(x) \,\big] \in \mathbb{R}^{N_{\text{if}} \times 2}
   $$
4. **联合变分能量目标函数**：
   $$
   \mathcal{L} = \operatorname{mean}(e_{\text{ritz}}) + \frac{\beta_c}{2}\operatorname{mean}(r_{\text{contact}}^2) + \frac{\beta_{\text{if}}}{2}\operatorname{mean}\!\left(r_{\text{if}, 0}^2 + r_{\text{if}, 1}^2\right) \in \mathbb{R}^{1}
   $$

## 契约与优化提示
- 区别于强形式二阶导 PDE，Deep Ritz 仅需一阶空间梯度能量项，但同时耦合异构点集（区域/接触面/界面）与非光滑单边 ReLU 惩罚。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。
