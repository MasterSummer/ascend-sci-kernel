# `M5-L3-06`: `fdtd_scalar_pml_wave_step`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`
- **来源模型与代表工作**：`ar4/deepwave` (*Richardson, 2023*; `deepwave` commit `9b4e62cf80e880dcd000b625abcb4703df256734`)

## 数学定义

在二维声波标量波动方程（全波形反演 FWI / 地震正演）中，给定波速场 $v \in \mathbb{R}^{n_y \times n_x}$、批量炮集当前与上一时刻波场 $u^n, u^{n-1} \in \mathbb{R}^{B \times n_y \times n_x}$、CPML 吸收边界辅助场 $(\psi_y, \psi_x, \zeta_y, \zeta_x) \in \mathbb{R}^{B \times n_y \times n_x}$ 以及一维 CPML 剖面 $(a_y, b_y) \in \mathbb{R}^{n_y}$、$(a_x, b_x) \in \mathbb{R}^{n_x}$，在空间精度阶数 $\text{accuracy} \in \{2, 4, 6, 8\}$（重点覆盖 4 阶与 8 阶中心有限差分模板）与网格间距 $(\Delta y, \Delta x, \Delta t)$ 下，执行 $T = n_{\text{steps}}$ 步多步时间推进，含震源注入与检波器采样（与 `src/deepwave/scalar.py` `_forward_step` / `scalar_python` 及 `src/deepwave/_regular_grid.py` 逐行一致）：

1. **一维 CPML 导数剖面**：
   $$\frac{\partial b_y}{\partial y} = D_y^{(1)} b_y, \qquad \frac{\partial b_x}{\partial x} = D_x^{(1)} b_x$$
2. **每时间步 $t = 0, \dots, n_{\text{steps}} - 1$**：
   - **检波器采样**：$r[t, b, k] = u^n[b, \text{receivers\_i}[b, k]]$
   - **高阶有限差分与 CPML 坐标伸展算子**：
     $$g_y = D_y^{(1)} u^n, \qquad g_x = D_x^{(1)} u^n$$
     $$\tau_y = (1 + b_y)\, D_y^{(2)} u^n + \frac{\partial b_y}{\partial y}\, g_y + D_y^{(1)}(a_y \psi_y)$$
     $$\tau_x = (1 + b_x)\, D_x^{(2)} u^n + \frac{\partial b_x}{\partial x}\, g_x + D_x^{(1)}(a_x \psi_x)$$
     $$w = (1 + b_y)\,\tau_y + a_y \zeta_y + (1 + b_x)\,\tau_x + a_x \zeta_x$$
   - **时间步进与 CPML 辅助场更新**：
     $$u^{n+1} = v^2 \Delta t^2\, w + 2 u^n - u^{n-1}$$
     $$\psi_y^{n+1} = b_y g_y + a_y \psi_y^n, \quad \psi_x^{n+1} = b_x g_x + a_x \psi_x^n, \quad \zeta_y^{n+1} = b_y \tau_y + a_y \zeta_y^n, \quad \zeta_x^{n+1} = b_x \tau_x + a_x \zeta_x^n$$
   - **震源散射注入**：$u^{n+1}[b, \text{sources\_i}[b, s]] \mathrel{+}= \text{source\_amplitudes}[t, b, s]$

## 契约与物理性质
- **常值场零导数保持**：`diffy2`/`diffx2` 采用差分配对形式 $(u_{i+k} - u_i) + (u_{i-k} - u_i)$，严格保证常值波场二阶导数为 0。
- **无 PML 能量守恒 / CPML 吸收耗散**：当 $a = b = 0$ 时退化为标准高阶声波 FDTD；启用 CPML 剖面时边界反射波被指数衰减。
- **硬件优化提示**：空间 4/8 阶模板、CPML 辅助场更新与震源/检波器 gather/scatter 可融合为单片上分块（halo tiling）微核，大幅降低 6 个波场张量的 HBM 带宽压力。
