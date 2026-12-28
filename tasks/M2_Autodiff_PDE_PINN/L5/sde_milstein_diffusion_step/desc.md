# `M2-L5-03`: `sde_milstein_diffusion_step`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L5`（v1.1 上游源码锚定新增）
- **来源模型与代表工作**：Neural SDE (*Li et al., AISTATS 2020*; *Kidger et al., ICML 2021*)、`google-research/torchsde`（`torchsde/_core/methods/milstein.py`：`BaseMilstein`, `MilsteinIto`, `MilsteinStratonovich`）

## 数学定义

强一阶（Strong Order 1.0）多步对角噪声（Diagonal-Noise）随机微分方程 **Milstein 积分算子**，同时支持 **Itô** 与 **Stratonovich** 两种随机微积分解释。设状态向量 $y(t) \in \mathbb{R}^{B \times D}$，自治耦合两层 MLP 漂移项（Drift）与逐分量两层 MLP 对角扩散项（Diffusion）定义为：

$$
f_\theta(y) = W_{f2}\,\sigma(W_{f1} y + b_{f1}) + b_{f2} \in \mathbb{R}^{B \times D}
$$

$$
g_{\phi, i}(y_i) = \sum_{r=1}^{H_g} W_{g2}[i, r]\,\sigma\!\big(W_{g1}[i, r]\,y_i + b_{g1}[i, r]\big) + b_{g2}[i], \qquad
g'_{\phi, i}(y_i) = \frac{\partial g_{\phi, i}(y_i)}{\partial y_i} = \sum_{r=1}^{H_g} W_{g2}[i, r]\,W_{g1}[i, r]\,\sigma'\!\big(W_{g1}[i, r]\,y_i + b_{g1}[i, r]\big)
$$

其中 $\sigma \in \{\text{tanh}, \text{silu}, \text{sin}\}$。给定步长 $\Delta t$ 与预采样布朗增量序列 $\Delta W \in \mathbb{R}^{S \times B \times D}$，从初态 $y_0 \in \mathbb{R}^{B \times D}$ 执行 $S$ 步 Milstein 递推更新：

$$
v_n = \begin{cases}
(\Delta W_n)^2 - \Delta t, & \text{sde\_type} = \text{"ito"} \\
(\Delta W_n)^2, & \text{sde\_type} = \text{"stratonovich"}
\end{cases}
$$

$$
y_{n+1} = y_n + f_\theta(y_n)\,\Delta t + g_\phi(y_n) \odot \Delta W_n + \frac{1}{2}\,g_\phi(y_n) \odot g'_\phi(y_n) \odot v_n, \qquad n = 0, \dots, S-1
$$

最终输出终端状态 $y_{\text{final}} = y_S \in \mathbb{R}^{B \times D}$。

## 契约与优化提示
- 1:1 严格对齐 `google-research/torchsde` 的 `MilsteinIto` 与 `MilsteinStratonovich` 步进公式（解析 $g'$ 与上游 `torch.autograd.grad(g, y, grad_outputs=0.5 * v * g)` 在 FP64 下误差 $< 10^{-16}$）。
- 逐分量对角扩散 $g_i(y_i)$ 严格满足可交换对角噪声条件（无 Lévy 面积项），确保 Milstein 方案具备真实强 1.0 阶收敛性，且满足 Itô-Stratonovich 转换恒等式。
- **核心优化机会**：多步 SDE 展开中，可将每步的漂移 MLP、对角扩散前向及其解析导数 $g'(y)$、以及 Milstein 二阶随机修正项融合为单步或分段片上持久化 Kernel，消除高频小步长下大量中间激活与自动微分建图开销。
