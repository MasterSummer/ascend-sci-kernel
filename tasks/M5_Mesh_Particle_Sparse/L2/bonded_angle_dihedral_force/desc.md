# `M5-L2-01`: `bonded_angle_dihedral_force`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：华为 `MindSPONGE`（CUDA & Ascend 原生定制核）、OpenMM、TorchMD（AMBER/CHARMM 力场）

## 数学定义

在经典全原子生物大分子力场（AMBER / CHARMM）中，同步计算 **2-体简谐键长**、**3-体简谐键角** 与 **4-体周期扭转二面角** 三类共价键合项的势能与解析保守力，并将各原子所受合力累加至 `forces [N, 3]`，输出分量势能 `energy = [E_bond, E_angle, E_dihedral]`：

1. **2-体简谐键长（Bonds）**：对键 $(i, j)$ 与参数 $(k_b, r_0)$，记 $\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$、$r = \|\mathbf{r}_{ij}\|_2$：
   $$E_{\text{bond}} = \frac{1}{2} k_b (r - r_0)^2, \qquad \mathbf{F}_i = -k_b (r - r_0) \frac{\mathbf{r}_{ij}}{r}, \qquad \mathbf{F}_j = -\mathbf{F}_i$$
2. **3-体简谐键角（Valence Angles）**：对角 $(i, j, k)$（顶点为 $j$）与参数 $(k_\theta, \theta_0)$，记 $\mathbf{u} = \mathbf{r}_i - \mathbf{r}_j$、$\mathbf{v} = \mathbf{r}_k - \mathbf{r}_j$、$\hat{\mathbf{u}} = \mathbf{u}/u$、$\hat{\mathbf{v}} = \mathbf{v}/v$、$c = \hat{\mathbf{u}} \cdot \hat{\mathbf{v}}$、$\theta = \arccos(c)$：
   $$E_{\text{angle}} = \frac{1}{2} k_\theta (\theta - \theta_0)^2$$
   $$\mathbf{F}_i = \frac{k_\theta (\theta - \theta_0)}{\sin\theta}\frac{\hat{\mathbf{v}} - c\hat{\mathbf{u}}}{u}, \qquad \mathbf{F}_k = \frac{k_\theta (\theta - \theta_0)}{\sin\theta}\frac{\hat{\mathbf{u}} - c\hat{\mathbf{v}}}{v}, \qquad \mathbf{F}_j = -(\mathbf{F}_i + \mathbf{F}_k)$$
3. **4-体周期二面角（Periodic Proper Dihedrals，Blondel-Karplus 稳定形式）**：对四元组 $(i, j, k, l)$ 与参数 $(k_\phi, n, \delta)$，记 $\mathbf{b}_1 = \mathbf{r}_j - \mathbf{r}_i$、$\mathbf{b}_2 = \mathbf{r}_k - \mathbf{r}_j$、$\mathbf{b}_3 = \mathbf{r}_l - \mathbf{r}_k$，法向量 $\mathbf{m} = \mathbf{b}_1 \times \mathbf{b}_2$、$\mathbf{n} = \mathbf{b}_2 \times \mathbf{b}_3$，扭转角 $\phi = \operatorname{atan2}\bigl(\|\mathbf{b}_2\|(\mathbf{b}_1 \cdot \mathbf{n}),\; \mathbf{m}\cdot\mathbf{n}\bigr)$：
   $$E_{\text{dih}} = k_\phi\bigl[1 + \cos(n\phi - \delta)\bigr], \qquad \frac{dE_{\text{dih}}}{d\phi} = -k_\phi n \sin(n\phi - \delta)$$
   记 $\mathbf{g}_i = -\frac{\|\mathbf{b}_2\|}{\|\mathbf{m}\|^2}\mathbf{m}$、$\mathbf{g}_l = +\frac{\|\mathbf{b}_2\|}{\|\mathbf{n}\|^2}\mathbf{n}$，则：
   $$\mathbf{g}_k = \frac{\mathbf{b}_1 \cdot \mathbf{b}_2}{\|\mathbf{b}_2\|^2}\mathbf{g}_i - \left(1 + \frac{\mathbf{b}_3 \cdot \mathbf{b}_2}{\|\mathbf{b}_2\|^2}\right)\mathbf{g}_l, \qquad \mathbf{g}_j = -(\mathbf{g}_i + \mathbf{g}_k + \mathbf{g}_l), \qquad \mathbf{F}_a = -\frac{dE_{\text{dih}}}{d\phi}\mathbf{g}_a$$

## 契约与物理性质
- **保守力严格一致**：$\mathbf{F} = -\nabla_{\mathbf{r}} (E_{\text{bond}} + E_{\text{angle}} + E_{\text{dihedral}})$。
- **牛顿第三定律与角动量守恒**：所有键/角/二面角仅依赖内坐标，总内力 $\sum_i \mathbf{F}_i = \mathbf{0}$ 且总内力矩 $\sum_i \mathbf{r}_i \times \mathbf{F}_i = \mathbf{0}$ 严格成立。
- **优化提示**：重点考察融合三类键合拓扑的向量化几何计算（叉积/点积/`atan2`）与高效原子力 Scatter 累加。
