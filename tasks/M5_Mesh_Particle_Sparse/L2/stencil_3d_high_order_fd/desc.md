# `M5-L2-04`: `stencil_3d_high_order_fd`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Metal-Sci (*ICML DL4Code*)、Berkeley 13 Dwarfs、华为 `MindFlow` / `MindElec`（3D CFD、地震波 RTM 与 FDTD）

## 数学定义

对含 Halo 边界的三维均匀网格标量场 $u \in \mathbb{R}^{B \times D \times H \times W}$（网格步长 $h = \text{dx} > 0$）计算内部有效区域 $\text{lap} \in \mathbb{R}^{B \times (D - 2R) \times (H - 2R) \times (W - 2R)}$ 上的三维拉普拉斯算子 $\Delta_h u \approx \frac{\partial^2 u}{\partial z^2} + \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial x^2}$。

支持五种经典高阶轴向星型与各向同性紧致 3D 有限差分模板（由 `stencil_type` 指定）：

1. **`star_7`**（$R = 1$，经典 7 点 2 阶精度 $O(h^2)$）：
   $$\Delta_h u = \frac{1}{h^2}\left(-6 u_{0,0,0} + \sum_{\|\mathbf{d}\|_1 = 1} u_{\mathbf{d}}\right)$$
2. **`star_13`**（$R = 2$，13 点 4 阶精度 $O(h^4)$）：
   $$\Delta_h u = \frac{1}{h^2}\left(-\frac{15}{2} u_{0,0,0} + \frac{4}{3}\sum_{\|\mathbf{d}\|_1 = 1} u_{\mathbf{d}} - \frac{1}{12}\sum_{\mathbf{d} \in \{\pm 2\mathbf{e}_a\}} u_{\mathbf{d}}\right)$$
3. **`star_19`**（$R = 3$，19 点 6 阶精度 $O(h^6)$）：
   $$\Delta_h u = \frac{1}{h^2}\left(-\frac{49}{6} u_{0,0,0} + \frac{3}{2}\sum_{\|\mathbf{d}\|_1 = 1} u_{\mathbf{d}} - \frac{3}{20}\sum_{\mathbf{d} \in \{\pm 2\mathbf{e}_a\}} u_{\mathbf{d}} + \frac{1}{90}\sum_{\mathbf{d} \in \{\pm 3\mathbf{e}_a\}} u_{\mathbf{d}}\right)$$
4. **`iso_19`**（$R = 1$，Patra-Karttunen 19 点各向同性 Mehrstellen 模板）：
   $$\Delta_h u = \frac{1}{h^2}\left(-4 u_{0,0,0} + \frac{1}{3}\sum_{6\text{ 面邻}} u + \frac{1}{6}\sum_{12\text{ 棱邻}} u\right)$$
5. **`iso_27`**（$R = 1$，O'Reilly-Beck / Patra-Karttunen 27 点各向同性模板）：
   $$\Delta_h u = \frac{1}{h^2}\left(-\frac{64}{15} u_{0,0,0} + \frac{7}{15}\sum_{6\text{ 面邻}} u + \frac{1}{10}\sum_{12\text{ 棱邻}} u + \frac{1}{30}\sum_{8\text{ 角邻}} u\right)$$

## 契约与物理/数值性质
- **多项式精确性**：所有 5 种模板在任意 3D 二次多项式 $u(x,y,z)$ 上均精确还原解析拉普拉斯；`star_13` 对 5 次多项式精确，`star_19` 对 7 次多项式精确。
- **边界契约**：输入须满足 $D, H, W > 2R$，仅输出不含 Halo 的内部有效区域。
- **优化提示**：典型的内存带宽受限 Stencil 范式，重点考察 2.5D/3D Halo 分块缓存（SharedMem/UB）、Z 轴寄存器流水（Register Queue）与零冗余 HBM 读取。
