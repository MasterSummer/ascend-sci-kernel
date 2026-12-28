# `M5-L3-07`: `sinkhorn_log_domain_ot`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`
- **来源模型与代表工作**：`jeanfeydy/geomloss` (*Feydy et al., AISTATS 2019*; `geomloss` commit `00e493f36bd6cc8471526e59afc07193a1926e47`)

## 数学定义

给定批量离散概率测度 $\alpha = \sum_{i=1}^{N} a_i \delta_{x_i}$ 与 $\beta = \sum_{j=1}^{M} b_j \delta_{y_j}$（其中 $a \in \mathbb{R}_{>0}^{B \times N}$、$b \in \mathbb{R}_{>0}^{B \times M}$、$x \in \mathbb{R}^{B \times N \times D}$、$y \in \mathbb{R}^{B \times M \times D}$），在正则化温度 $\varepsilon > 0$、距离阶数 $p \in \{1, 2\}$ 及迭代次数 $K = n_{\text{iters}}$ 下，使用对数域稳定化对称 Sinkhorn 算法计算熵正则最优传输代价 / 去偏 Sinkhorn 散度 $S_\varepsilon(\alpha, \beta)$ 及最优对偶势 $(f, g)$（与 `src/geomloss/_legacy/sinkhorn_samples.py` `softmin_tensorized` 及 `src/geomloss/ot/_abstract_solvers/sinkhorn_ot.py` `sinkhorn_loop` 逐行一致）：

1. **地面代价矩阵**：
   $$C(x, y)_{ij} = \begin{cases}\frac{1}{2}\|x_i - y_j\|_2^2, & p = 2, \\ \|x_i - y_j\|_2, & p = 1.\end{cases}$$
2. **对数域 Soft-C-Transform**（`softmin_tensorized`）：
   $$\operatorname{softmin}_\varepsilon(C_{xy}, h)_i = -\varepsilon \log\sum_{j=1}^{M} \exp\!\left(h_j - \frac{C_{xy,ij}}{\varepsilon}\right)$$
3. **对称 Sinkhorn 对偶迭代与去偏自相关势**：
   记 $\tilde{a}_i = \log a_i$、$\tilde{b}_j = \log b_j$。初始化：
   $$f_{ba}^{(0)} = \operatorname{softmin}_\varepsilon(C_{xy}, \tilde{b}), \qquad g_{ab}^{(0)} = \operatorname{softmin}_\varepsilon(C_{yx}, \tilde{a})$$
   若 `debias = True`，同时初始化 $f_{aa}^{(0)} = \operatorname{softmin}_\varepsilon(C_{xx}, \tilde{a})$、$g_{bb}^{(0)} = \operatorname{softmin}_\varepsilon(C_{yy}, \tilde{b})$。
   随后执行 $K$ 轮对称阻尼更新（`0.5 * (old + new)`）及最后 1 轮并行外推：
   $$f_{ba} \leftarrow \tfrac{1}{2}\bigl(f_{ba} + \operatorname{softmin}_\varepsilon(C_{xy}, \tilde{b} + g_{ab}/\varepsilon)\bigr), \qquad g_{ab} \leftarrow \tfrac{1}{2}\bigl(g_{ab} + \operatorname{softmin}_\varepsilon(C_{yx}, \tilde{a} + f_{ba}/\varepsilon)\bigr)$$
   $$f_{aa} \leftarrow \tfrac{1}{2}\bigl(f_{aa} + \operatorname{softmin}_\varepsilon(C_{xx}, \tilde{a} + f_{aa}/\varepsilon)\bigr), \qquad g_{bb} \leftarrow \tfrac{1}{2}\bigl(g_{bb} + \operatorname{softmin}_\varepsilon(C_{yy}, \tilde{b} + g_{bb}/\varepsilon)\bigr)$$
4. **去偏 Sinkhorn 散度与对偶势输出**：
   - `debias = True`：$f = f_{ba} - f_{aa}$，$g = g_{ab} - g_{bb}$，$S_\varepsilon(\alpha, \beta) = \langle a, f \rangle + \langle b, g \rangle + \frac{\varepsilon}{2}(\sum a - \sum b)^2$
   - `debias = False`：$f = f_{ba}$，$g = g_{ab}$，$\text{OT}_\varepsilon(\alpha, \beta) = \langle a, f \rangle + \langle b, g \rangle$

## 契约与物理性质
- **零自散度与对称性**：当 $\alpha = \beta$ 且 `debias = True` 时，$S_\varepsilon(\alpha, \alpha) \equiv 0$ 且 $f \equiv 0, g \equiv 0$；对任意 $\alpha, \beta$，$S_\varepsilon(\alpha, \beta) = S_\varepsilon(\beta, \alpha) \ge 0$。
- **对数域数值稳定性**：全流程基于 `logsumexp` 实现，无 $\exp(-C/\varepsilon)$ 下溢风险。
- **算子融合提示**：`C_xy` 构造与 `logsumexp` 归约采用类 FlashAttention 在线分块（online tile-wise log-sum-exp）可彻底消除 $O(BNM)$ 显存占用。
