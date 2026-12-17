# `M1-L5-01`: `pme_full_bspline_fft_force`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L5`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：`torch-pme` (*Loche et al., JCP 2025*)、华为 `MindSPONGE` (*Zhang et al., 2022*)、`OpenMM`、Smooth Particle Mesh Ewald (*Essmann et al., JCP 1995*)

## 数学定义

工业标准平滑粒子网格 Ewald（Smooth Particle Mesh Ewald, SPME）全链路长程静电势能与解析原子力求解算子，支持一般正交/三斜周期性晶胞 `cell` $\in \mathbb{R}^{3 \times 3}$（行向量为晶格基矢 $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$，体积 $V = |\det(\text{cell})|$）。给定 $N$ 个粒子的笛卡尔坐标 `positions` $\in \mathbb{R}^{N \times 3}$、部分电荷 `charges` $\in \mathbb{R}^{N}$、三维网格 $(K_1, K_2, K_3) = (\text{nx}, \text{ny}, \text{nz})$、Ewald 劈裂参数 $\alpha > 0$ 与基数 B 样条阶数 $p \in \{4, 6\}$：

1. **缩放分数坐标与 $p$ 阶基数 B 样条电荷散布（3D B-spline Charge Spread）**：
   $$
   \mathbf{u}_i = \bigl((\mathbf{r}_i\, \text{cell}^{-1}) \bmod 1\bigr) \odot (K_1, K_2, K_3), \qquad \mathbf{g}_i = \lfloor \mathbf{u}_i \rfloor,\quad \mathbf{f}_i = \mathbf{u}_i - \mathbf{g}_i
   $$
   利用 Cox-de Boor 递推计算 $M_p(f_\gamma + s)$ 与导数 $M'_p(f_\gamma + s)$（$s = 0, \dots, p - 1$），将粒子电荷散布至 $p^3$ 个周期网格点：
   $$
   Q[(g_{i,1}-s_1)\bmod K_1,\; (g_{i,2}-s_2)\bmod K_2,\; (g_{i,3}-s_3)\bmod K_3] \mathrel{+}= q_i \prod_{\gamma=1}^{3} M_p(f_{i,\gamma} + s_\gamma)
   $$
2. **3D RFFT 与倒空间影响函数卷积**：
   令倒格矢 $\mathbf{k}(\mathbf{m}) = 2\pi\, \mathbf{m} (\text{cell}^{-1})^T$，B 样条修正模方 $|b_\gamma(m)|^2 = \left|\sum_{k=0}^{p-2} M_p(k+1) e^{2\pi i m k / K_\gamma}\right|^{-2}$，定义倒空间实对称影响函数（$\mathbf{m} = \mathbf{0}$ 置零）：
   $$
   G(\mathbf{m}) = \frac{4\pi}{V |\mathbf{k}(\mathbf{m})|^2} \exp\!\left(-\frac{|\mathbf{k}(\mathbf{m})|^2}{4\alpha^2}\right) \prod_{\gamma=1}^{3} |b_\gamma(m_\gamma)|^2
   $$
   执行三维实数 FFT $\hat{Q} = \operatorname{RFFTN}(Q)$ 与逆变换 $\Phi = \operatorname{IRFFTN}(G \odot \hat{Q},\, s=(K_1, K_2, K_3),\, \text{norm}=\text{"forward"})$，得到倒空间静电势能：
   $$
   E_{\text{rec}} = \frac{1}{2} \sum_{\mathbf{k}} Q_{\mathbf{k}}\, \Phi_{\mathbf{k}}
   $$
3. **3D B 样条解析力聚合（Analytical Force Gather）**：
   因为 $G$ 实对称，$\partial E_{\text{rec}} / \partial Q_{\mathbf{k}} = \Phi_{\mathbf{k}}$，故精确解析原子力 $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E_{\text{rec}}$ 为：
   $$
   F_{i, \gamma}^{\text{frac}} = -q_i K_\gamma \sum_{s_1, s_2, s_3 = 0}^{p-1} \Phi[(\mathbf{g}_i - \mathbf{s}) \bmod \mathbf{K}]\, \frac{\partial}{\partial u_\gamma}\!\left(\prod_{\beta=1}^{3} M_p(f_{i,\beta} + s_\beta)\right), \qquad \mathbf{F}_i = \mathbf{F}_i^{\text{frac}} (\text{cell}^{-1})^T
   $$

## 契约与优化提示
- 高斯静电单位制（$k_e = 1$）；能量 `energy` 输出形状 `[1]`，力 `forces` 输出形状 `[N, 3]`，精确满足 $\mathbf{F} = -\nabla_{\mathbf{r}} E_{\text{rec}}$。
- **全链路系统挑战**：该 L5 算子将不规则粒子原子累加散布（`scatter_add`）、三维混合基 RFFT/IRFFT 与 $p^3$ 邻域插值力聚合端到端耦合；在昇腾 NPU 上需针对电荷散布冲突、3D 网格转置与力回聚做空间网格重排与算子融合。
- 需支持对 `positions` 与 `charges` 的可微梯度（用于长程机器学习力场训练）。
