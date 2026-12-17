# `M5-L3-04`: `ewald_reciprocal_sum`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：CACE-LES (*Cheng, Nature Communications / arXiv 2024*)、`torch-pme` (*Loche et al., JCP 2025*)、华为 `MindChemistry` / `MindSPONGE`

## 数学定义

在周期性原子体系（晶胞体积 $V > 0$，Ewald 分裂参数 $\alpha > 0$，库仑常数 $k_e$）中，给定 $N$ 个原子的坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、电荷 $q \in \mathbb{R}^{N}$ 以及 $N_k$ 个倒易空间波矢 $\mathbf{k}_m \in \mathbb{R}^{3}$（$m = 0, \dots, N_k - 1$），计算可微倒易空间 Ewald 长程静电势能 $E_{\text{recip}}$、解析保守力 $\mathbf{F} = -\nabla_{\mathbf{r}} E_{\text{recip}}$ 以及每原子静电势 $\phi = \frac{\partial E_{\text{recip}}}{\partial q}$：

1. **倒易空间影响函数**（对 $\mathbf{k}_m = \mathbf{0}$ 置 $G(\mathbf{0}) = 0$，对应中和背景锡箔边界）：
   $$G(\mathbf{k}_m) = \frac{4\pi k_e}{V}\frac{\exp\!\left(-\|\mathbf{k}_m\|_2^2 / (4\alpha^2)\right)}{\|\mathbf{k}_m\|_2^2}$$
2. **结构因子（纯实数三角分解，100% 适配无复数硬件）**：
   $$C_m = \sum_{j=0}^{N-1} q_j \cos(\mathbf{k}_m \cdot \mathbf{r}_j), \qquad D_m = \sum_{j=0}^{N-1} q_j \sin(\mathbf{k}_m \cdot \mathbf{r}_j)$$
3. **倒易空间静电总能量**：
   $$E_{\text{recip}} = \frac{1}{2}\sum_{m=0}^{N_k - 1} G(\mathbf{k}_m)\bigl(C_m^2 + D_m^2\bigr)$$
4. **解析保守力与每原子静电势**：
   $$\mathbf{F}_j = -\nabla_{\mathbf{r}_j} E_{\text{recip}} = q_j \sum_{m=0}^{N_k - 1} G(\mathbf{k}_m)\bigl[C_m \sin(\mathbf{k}_m \cdot \mathbf{r}_j) - D_m \cos(\mathbf{k}_m \cdot \mathbf{r}_j)\bigr]\mathbf{k}_m$$
   $$\phi_j = \frac{\partial E_{\text{recip}}}{\partial q_j} = \sum_{m=0}^{N_k - 1} G(\mathbf{k}_m)\bigl[C_m \cos(\mathbf{k}_m \cdot \mathbf{r}_j) + D_m \sin(\mathbf{k}_m \cdot \mathbf{r}_j)\bigr]$$

## 契约与物理性质
- **保守力与电势严格一致**：$\mathbf{F} = -\nabla_{\mathbf{r}} E_{\text{recip}}$，$\phi = \nabla_{q} E_{\text{recip}}$，且满足欧拉齐次关系 $E_{\text{recip}} = \frac{1}{2}\sum_j q_j \phi_j$。
- **牛顿第三定律**：$\sum_{j=0}^{N-1} \mathbf{F}_j = \sum_m G(\mathbf{k}_m)(C_m D_m - D_m C_m)\mathbf{k}_m \equiv \mathbf{0}$ 恒成立。
- **平移不变性**：全体原子平移任意常数向量 $\Delta\mathbf{r}$ 不改变 $E_{\text{recip}}$、$\mathbf{F}$ 与 $\phi$。
- **优化提示**：相位矩阵 $\Phi = \mathbf{r}\mathbf{k}^\top$ 与结构因子/力回投影均为标准 GEMM（Cube 友好），配合 $N_k$ 分块与 `sincos` 向量融合可消除 $[N, N_k]$ 中间矩阵 HBM 读写。
