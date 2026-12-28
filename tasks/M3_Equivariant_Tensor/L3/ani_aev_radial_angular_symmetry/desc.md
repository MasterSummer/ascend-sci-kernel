# `M3-L3-03`: `ani_aev_radial_angular_symmetry`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（v1.1 源码落地）
- **来源模型与代表工作**：`aiqm/torchani` (`AEVComputer`, `ANIRadial`, `ANIAngular`, *Gao et al., J. Chem. Inf. Model. 2020*)、ANI-1 / ANI-1x / ANI-2x (*Smith et al., Chem. Sci. 2017*)、Behler-Parrinello 对称函数 (*PRL 2007*)

## 数学定义

严格遵循 **`aiqm/torchani`** (`torchani/aev/_computer.py` 与 `torchani/aev/_terms.py`) 实现 Behler-Parrinello / ANI 修正型 **2-体径向 + 3-体角向原子环境向量（Atomic Environment Vector, AEV）** 描述符。给定批量分子坐标 $\mathbf{R} \in \mathbb{R}^{B \times A \times 3}$ 与元素索引 $z \in \{0, \dots, S-1\}^{B \times A}$（填充原子 $z=-1$ 跳过）：

1. **余弦截断函数（Cosine Cutoff）**：
   $$
   f_c(R_{ij}; R_C) =
   \begin{cases}
   \tfrac{1}{2}\left[\cos\!\left(\dfrac{\pi R_{ij}}{R_C}\right) + 1\right], & R_{ij} < R_C \\
   0, & R_{ij} \ge R_C
   \end{cases}
   $$
2. **2-体径向对称函数**（含 NeuroChem / TorchANI `0.25` 缩放系数，按邻居物种 $s_j \in \{0, \dots, S-1\}$ 分通道累加）：
   $$
   G^{R}_{i, s, m} = \sum_{\substack{j \ne i,\, z_j = s \\ R_{ij} < R_C^R}} 0.25 \cdot \exp\!\left(-\eta_R (R_{ij} - R_m^R)^2\right) f_c(R_{ij}; R_C^R)
   $$
   拼接为形状 $[B, A, S \cdot M_r]$ 的径向子向量。
3. **3-体修正角向对称函数**（对中心原子 $i$ 的所有无序邻居对 $\{j, k\}$，$j < k$ 且 $R_{ij}, R_{ik} < R_C^A$，按无序物种对上三角通道 $\mathrm{triu}(z_j, z_k) \in \{0, \dots, \tfrac{S(S+1)}{2}-1\}$ 累加）：
   - 夹角计算采用 TorchANI 数值防 NaN 约定：
     $$
     \cos\theta_{ijk} = \frac{\mathbf{r}_{ij} \cdot \mathbf{r}_{ik}}{\max(R_{ij} R_{ik}, 10^{-10})}, \qquad \tilde{\theta}_{ijk} = \arccos(0.95 \cos\theta_{ijk})
     $$
   - 角向项与径向平均项外积后乘截断积 $f_c(R_{ij}; R_C^A) f_c(R_{ik}; R_C^A)$：
     $$
     G^{A}_{i, p, a, t} = \sum_{\substack{j < k,\, j,k \ne i \\ \mathrm{triu}(z_j, z_k) = p \\ R_{ij}, R_{ik} < R_C^A}}
     2 \left(\frac{1 + \cos(\tilde{\theta}_{ijk} - \theta_t)}{2}\right)^{\zeta}
     \exp\!\left(-\eta_A \left(\frac{R_{ij} + R_{ik}}{2} - R_a^A\right)^2\right)
     f_c(R_{ij}; R_C^A)\, f_c(R_{ik}; R_C^A)
     $$
   按 $(p, a, t)$ 展平为 $[B, A, \tfrac{S(S+1)}{2} M_a M_t]$，并与径向部分沿最后一维拼接输出完整 `aev`。

## 契约与优化提示
- 要求 $R_C^A \le R_C^R$、`coords.shape == [B, A, 3]`、`species.shape == [B, A]`。
- 严格满足 $E(3)$ 刚体旋转/平移/镜像不变性与原子置换等变性，并支持对 `coords` 的端到端求导（分子力 $\mathbf{F} = -\nabla_{\mathbf{R}} E$）。
- 硬件实现可通过半邻居表筛选与中心原子局部邻居块（类似 cuAEV）避免 $O(B A^3)$ 稠密三元组展开，并融合径向/角向 `index_add` 累加。
