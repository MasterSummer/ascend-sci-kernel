# `M5-L2-05`: `scvi_zinb_likelihood_grad`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`
- **来源模型与代表工作**：`scverse/scvi-tools` (*Lopez et al., Nature Methods 2018*; `scvi-tools` commit `71fb046aa292ac4082c9cea752fee95e8176f5d1`)

## 数学定义

在单细胞转录组学（scRNA-seq）变分自编码器（scVI）中，对基因表达计数矩阵 $x \in \mathbb{R}_{\ge 0}^{N \times G}$、负二项均值 $\mu \in \mathbb{R}_{>0}^{N \times G}$、逆离散度 $\theta \in \mathbb{R}_{>0}^{N \times G}$ 以及零膨胀 dropout logit $\pi \in \mathbb{R}^{N \times G}$，计算数值稳定的零膨胀负二项（ZINB）逐元素对数似然 $\mathcal{L} = \log p_{\text{ZINB}}(x \mid \mu, \theta, \pi)$ 及其解析梯度 $(\frac{\partial \mathcal{L}}{\partial \mu}, \frac{\partial \mathcal{L}}{\partial \theta}, \frac{\partial \mathcal{L}}{\partial \pi})$：

1. **稳定化负二项对数比率**（与 `src/scvi/distributions/_negative_binomial.py` `_log_nb_rates` 逐行一致，消除 $\mu \gg \theta$ 时的灾难性相消）：
   $$r_\theta = -\operatorname{log1p}\!\left(\frac{\mu}{\theta + \varepsilon}\right), \qquad r_\mu = -\operatorname{log1p}\!\left(\frac{\theta}{\mu + \varepsilon}\right)$$
   $$s_\pi = \operatorname{softplus}(-\pi), \qquad z = -\pi + \theta\, r_\theta$$
2. **分支对数似然**（与 `log_zinb_positive` 逐行一致）：
   - 零计数分支（$x < \varepsilon$）：
     $$\mathcal{L}_0 = \operatorname{softplus}(z) - s_\pi = \log\!\left(e^{-\pi} + \left(\frac{\theta + \varepsilon}{\theta + \varepsilon + \mu}\right)^\theta\right) - \operatorname{softplus}(-\pi)$$
   - 正计数分支（$x \ge \varepsilon$）：
     $$\mathcal{L}_+ = -s_\pi + z + x\, r_\mu + \ln\Gamma(x + \theta) - \ln\Gamma(\theta) - \ln\Gamma(x + 1)$$
   $$\mathcal{L} = \mathbb{I}(x < \varepsilon)\,\mathcal{L}_0 + \mathbb{I}(x \ge \varepsilon)\,\mathcal{L}_+$$
3. **逐元素解析梯度**：
   - 对零计数分支（$p_0 = \sigma(z)$）：
     $$\frac{\partial \mathcal{L}_0}{\partial \mu} = -\frac{p_0 \theta}{\theta + \varepsilon + \mu}, \qquad \frac{\partial \mathcal{L}_0}{\partial \theta} = p_0\!\left(r_\theta + \frac{\theta\mu}{(\theta+\varepsilon)(\theta+\varepsilon+\mu)}\right), \qquad \frac{\partial \mathcal{L}_0}{\partial \pi} = \sigma(-\pi) - \sigma(z)$$
   - 对正计数分支（$\psi$ 为 digamma 函数）：
     $$\frac{\partial \mathcal{L}_+}{\partial \mu} = -\frac{\theta}{\theta + \varepsilon + \mu} + \frac{x\theta}{(\mu+\varepsilon)(\mu+\varepsilon+\theta)}, \qquad \frac{\partial \mathcal{L}_+}{\partial \theta} = r_\theta + \frac{\theta\mu}{(\theta+\varepsilon)(\theta+\varepsilon+\mu)} - \frac{x}{\mu+\varepsilon+\theta} + \psi(x+\theta) - \psi(\theta), \qquad \frac{\partial \mathcal{L}_+}{\partial \pi} = -\sigma(\pi)$$

## 契约与物理性质
- **严格对数概率归一性**：对固定 $(\mu, \theta, \pi)$，$\sum_{k=0}^\infty \exp(\mathcal{L}(k)) = 1$（至 $O(\varepsilon)$ 截断精度）。
- **无相消大计数稳定性**：使用 `log1p` 单比率形式，在 $x/\theta > 10^5$ 场景下 FP32 梯度仍保持有效精度（对应 `scvi-tools#4086`）。
- **单遍融合机会**：`lgamma`/`digamma`/`log1p`/`softplus` 融合为单次逐元素遍历，避免 6+ 中间张量 HBM 落盘。
