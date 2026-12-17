# `M5-L3-03`: `lbm_d3q19_collision_streaming`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：NVIDIA Warp / Metal-Sci、华为 `MindFlow`、Qian-d'Humières-Lallemand (*1992*) 可微格子玻尔兹曼 CFD 求解器

## 数学定义

在三维均匀周期网格 $(N_x, N_y, N_z)$ 上，采用 SoA（Structure-of-Arrays）布局的 D3Q19 粒子分布函数 $f \in \mathbb{R}^{B \times 19 \times N_x \times N_y \times N_z}$，在单算子内融合 **宏观矩提取 + BGK 碰撞松弛 + 周期拉取迁移（Pull Streaming）**。

1. **D3Q19 离散速度集与权系数**（声速平方 $c_s^2 = \frac{1}{3}$）：
   - $q = 0$：静止 $\mathbf{c}_0 = (0, 0, 0)$，$w_0 = \frac{1}{3}$
   - $q = 1 \dots 6$：6 个面邻 $\mathbf{c}_q \in \{(\pm 1,0,0), (0,\pm 1,0), (0,0,\pm 1)\}$，$w_q = \frac{1}{18}$
   - $q = 7 \dots 18$：12 个棱邻 $\mathbf{c}_q \in \{(\pm 1,\pm 1,0), (\pm 1,0,\pm 1), (0,\pm 1,\pm 1)\}$，$w_q = \frac{1}{36}$
2. **宏观密度与速度矩**：
   $$\rho(\mathbf{x}) = \sum_{q=0}^{18} f_q(\mathbf{x}), \qquad \mathbf{u}(\mathbf{x}) = \frac{1}{\rho(\mathbf{x})}\sum_{q=0}^{18} f_q(\mathbf{x})\,\mathbf{c}_q$$
3. **二阶 Hermite 平衡态分布与 BGK 碰撞**（松弛频率 $\omega = 1/\tau \in (0, 2)$，运动粘性 $\nu = c_s^2(\frac{1}{\omega} - \frac{1}{2})$）：
   $$f_q^{\text{eq}}(\rho, \mathbf{u}) = w_q\,\rho\left(1 + 3(\mathbf{c}_q \cdot \mathbf{u}) + \frac{9}{2}(\mathbf{c}_q \cdot \mathbf{u})^2 - \frac{3}{2}\|\mathbf{u}\|_2^2\right)$$
   $$f_q^*(\mathbf{x}) = (1 - \omega) f_q(\mathbf{x}) + \omega f_q^{\text{eq}}(\rho(\mathbf{x}), \mathbf{u}(\mathbf{x}))$$
4. **周期拉取迁移（Periodic Pull Streaming）**：
   $$f_q^{\text{next}}(\mathbf{x}) = f_q^*\bigl((\mathbf{x} - \mathbf{c}_q) \bmod (N_x, N_y, N_z)\bigr)$$

## 契约与物理性质
- **局部与全局质量/动量严格守恒**：由于 D3Q19 权系数满足 $\sum w_q = 1$、$\sum w_q c_{q,\alpha} c_{q,\beta} = \frac{1}{3}\delta_{\alpha\beta}$，碰撞前后局部质量与动量严格守恒，经周期迁移后全域总质量 $\sum_{\mathbf{x}} \rho$ 与总三维动量 $\sum_{\mathbf{x}} \rho\mathbf{u}$ 严格守恒。
- **均匀平衡态不动点**：若初始场为均匀平衡分布 $f_q^{\text{eq}}(\rho_0, \mathbf{u}_0)$，则任意 $\omega$ 下 $f^{\text{next}} \equiv f$。
- **优化提示**：重点考察 SoA 合并访存、片上寄存器一次性完成 19 通道矩规约与 BGK 碰撞，并融合 Pull/AA-pattern 迁移消除中间张量写回 HBM。
