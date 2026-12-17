# `M5-L1-02`: `md_velocity_verlet_fire_step`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L1`（P2，昇腾高适配 Batch1）
- **来源模型与代表工作**：NVIDIA ALCHEMI / `nvalchemiops`、TorchSim (*2025*)、华为 `MindSPONGE`

## 数学定义

分子动力学时间步积分与结构弛豫融合更新算子，在单次访存中对 $N$ 个粒子的坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、速度 $\mathbf{v} \in \mathbb{R}^{N \times 3}$、受力 $\mathbf{F} \in \mathbb{R}^{N \times 3}$ 与逆质量 $m^{-1} \in \mathbb{R}^{N}$ 执行同步更新，消除小 Kernel 调度延迟。支持三种标准模式（由 `mode` 指定）：

1. **`verlet`（Velocity Verlet 第一阶段：半步速度推进 + 全步坐标漂移）**：
   $$\mathbf{v}_{\text{new}} = \mathbf{v} + \frac{\Delta t}{2} m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r} + \Delta t \, \mathbf{v}_{\text{new}}$$
2. **`verlet_kick`（Velocity Verlet 第二阶段：受力更新后的后半步速度推进）**：
   $$\mathbf{v}_{\text{new}} = \mathbf{v} + \frac{\Delta t}{2} m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r}$$
3. **`fire`（Fast Inertial Relaxation Engine，Bitzek et al., *PRL 2006*）**：
   计算全局功率 $P = \sum_{i=0}^{N-1} \mathbf{F}_i \cdot \mathbf{v}_i$、全局范数 $\|\mathbf{F}\|_2$ 与 $\|\mathbf{v}\|_2$：
   - 若 $P > 0$（沿能量下降方向加速）：
     $$\mathbf{v}_{\text{mix}} = (1 - \alpha)\mathbf{v} + \alpha \frac{\|\mathbf{v}\|_2}{\|\mathbf{F}\|_2 + 10^{-12}} \mathbf{F}, \qquad \mathbf{v}_{\text{new}} = \mathbf{v}_{\text{mix}} + \Delta t \, m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r} + \Delta t \, \mathbf{v}_{\text{new}}$$
   - 若 $P \le 0$（越过极小点，清空惯性速度并减半步长 $\Delta t_{\text{dec}} = 0.5\Delta t$）：
     $$\mathbf{v}_{\text{new}} = \Delta t_{\text{dec}} \, m^{-1} \mathbf{F}, \qquad \mathbf{r}_{\text{new}} = \mathbf{r} + \Delta t_{\text{dec}} \, \mathbf{v}_{\text{new}}$$

当周期盒边长 `box_len > 0` 时，对更新后的坐标施加周期盒包裹：
$$\mathbf{r}_{\text{new}} \leftarrow \mathbf{r}_{\text{new}} - L \left\lfloor \frac{\mathbf{r}_{\text{new}}}{L} \right\rfloor \in [0, L)^3$$

## 契约与物理性质
- **辛守恒与时间可逆性**：交替调用 `verlet` $\to$ 力评估 $\to$ `verlet_kick` 构成完整二阶辛 Velocity Verlet 积分器，对谐振子等保守系统严格时间可逆且无长期能量漂移。
- **能量单调弛豫**：`fire` 模式利用全局功率判据自动对齐速度与力方向并在 $P \le 0$ 时重置速度，快速收敛至势能极小点。
- **优化提示**：`verlet` / `verlet_kick` 为纯访存受限逐点融合；`fire` 需一次全局规约（$P, \|\mathbf{F}\|_2^2, \|\mathbf{v}\|_2^2$）融合一次向量更新，重点消除多余 HBM 往返。
