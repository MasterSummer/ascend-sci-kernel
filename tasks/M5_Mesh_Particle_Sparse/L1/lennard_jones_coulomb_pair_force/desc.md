# `M5-L1-01`: `lennard_jones_coulomb_pair_force`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L1`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenMM (*Eastman et al.*)、华为 `MindSPONGE` (*2022*)、JAX-MD、Metal-Sci

## 数学定义

在经典分子动力学（MD）短程非键相互作用中，给定 $N$ 个粒子的三维坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、每粒子 Lennard-Jones 参数 $\sigma, \epsilon \in \mathbb{R}^{N}$、电荷 $q \in \mathbb{R}^{N}$ 以及固定宽度的对称邻居表 $\text{nbr\_idx} \in \mathbb{Z}^{N \times M}$（无效填充槽位为 `-1`），在截断半径 $r_c > 0$ 内计算**力移位（Shifted-Force）Lennard-Jones 12-6 + 力移位截断库仑（Shifted-Force Coulomb）**势能与解析保守力。

对粒子 $i$ 与有效邻居 $j = \text{nbr\_idx}[i, m] \ge 0$：
1. 位移向量（当 `box_len > 0` 时施加立方周期盒最小像约定 MIC）：
   $$\mathbf{r}_{ij} = (\mathbf{r}_i - \mathbf{r}_j) - L \operatorname{round}\!\left(\frac{\mathbf{r}_i - \mathbf{r}_j}{L}\right), \qquad r = \|\mathbf{r}_{ij}\|_2$$
2. Lorentz-Berthelot 组合规则：
   $$\sigma_{ij} = \frac{1}{2}(\sigma_i + \sigma_j), \qquad \epsilon_{ij} = \sqrt{\epsilon_i \epsilon_j}$$
3. 在 $0 < r < r_c$ 时，力移位势能与径向导数满足在 $r = r_c$ 处势能与力双连续归零：
   - **Lennard-Jones 12-6**：
     $$u_{\text{LJ}}(r) = 4\epsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^6\right], \qquad u'_{\text{LJ}}(r) = -\frac{24\epsilon_{ij}}{r}\left[2\left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^6\right]$$
     $$\tilde{u}_{\text{LJ}}(r) = u_{\text{LJ}}(r) - u_{\text{LJ}}(r_c) - (r - r_c) u'_{\text{LJ}}(r_c), \qquad \tilde{u}'_{\text{LJ}}(r) = u'_{\text{LJ}}(r) - u'_{\text{LJ}}(r_c)$$
   - **移位力库仑（Shifted-Force Coulomb）**：
     $$\tilde{u}_{\text{C}}(r) = k_e q_i q_j \left(\frac{1}{r} - \frac{1}{r_c} + \frac{r - r_c}{r_c^2}\right), \qquad \tilde{u}'_{\text{C}}(r) = k_e q_i q_j \left(-\frac{1}{r^2} + \frac{1}{r_c^2}\right)$$
4. 单粒子势能（对称全邻居表每对计两次，取因子 $\frac{1}{2}$）与解析保守力：
   $$E_i = \frac{1}{2}\sum_{j \in \mathcal{N}(i),\, 0 < r < r_c} \bigl(\tilde{u}_{\text{LJ}}(r) + \tilde{u}_{\text{C}}(r)\bigr), \qquad \mathbf{F}_i = -\sum_{j \in \mathcal{N}(i),\, 0 < r < r_c} \bigl(\tilde{u}'_{\text{LJ}}(r) + \tilde{u}'_{\text{C}}(r)\bigr)\frac{\mathbf{r}_{ij}}{r}$$

## 契约与物理性质
- **保守力严格一致**：对任意对称邻居表（$j \in \mathcal{N}(i) \Leftrightarrow i \in \mathcal{N}(j)$），解析力严格满足 $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} \sum_k E_k$。
- **牛顿第三定律**：内力合力严格守恒 $\sum_{i=0}^{N-1} \mathbf{F}_i = \mathbf{0}$。
- **截断光滑性**：$r \ge r_c$ 或 $\text{nbr\_idx} < 0$ 贡献严格为 $0$，且在 $r \to r_c^-$ 处能量与力均连续趋于 $0$。
- **优化提示**：重点考察按粒子分块将邻居坐标/参数加载到片上 UB/SharedMem、避免 $r^{-12}$ 重复开方/除法（仅需一次 `rsqrt(r2)`）与向量化归约。
