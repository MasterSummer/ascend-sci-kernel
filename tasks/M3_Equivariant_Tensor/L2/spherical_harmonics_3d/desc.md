# `M3-L2-01`: `spherical_harmonics_3d`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L2`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`e3nn/e3nn` (`e3nn.o3.SphericalHarmonics` / `_spherical_harmonics`)、MACE (*NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)、NVIDIA cuEquivariance、EquiTriton

## 数学定义

严格遵循 **`e3nn.o3.SphericalHarmonics`** 标准笛卡尔约定（以 $y$ 轴为极轴，使得 $l=1$ 实球谐分量与笛卡尔向量 $(x, y, z)$ 一一对齐：$Y_1(\hat{\mathbf{r}}) = \sqrt{3}(\hat{x}, \hat{y}, \hat{z})$；等价于 Wikipedia 实球谐表在坐标重排 $(y, z, x)$ 处的取值），将 3D 边方向矢量 $\mathbf{r}_e = (x_e, y_e, z_e) \in \mathbb{R}^3$（$e = 0, \dots, E-1$）投影至阶数 $l = 0, 1, \dots, L_{\max}$（最高 $L_{\max} = 6$）的实球谐函数基 $Y_l^m(\hat{\mathbf{r}}_e)$，输出维度为 $D = (L_{\max} + 1)^2$：

1. **单位化**：采用 `torch.nn.functional.normalize(vec, dim=-1)`（零向量安全输出零，避免 NaN）：
   - 当 $\|\mathbf{r}\|_2 = 0$ 时，$Y_0^0 = c_0$ 且所有 $l \ge 1$ 分量为 $0$。
2. **`e3nn` 精确递推笛卡尔多项式展开（`component` 归一化基）**：
   - $l = 0$：$Y_0^0 = 1$
   - $l = 1$：$Y_1 = \sqrt{3}\,(x, y, z)$
   - $l = 2$：
     $$Y_2 = \Big(\sqrt{15}\,xz,\; \sqrt{15}\,xy,\; \sqrt{5}\bigl(y^2 - \tfrac{1}{2}(x^2 + z^2)\bigr),\; \sqrt{15}\,yz,\; \tfrac{\sqrt{15}}{2}(z^2 - x^2)\Big)$$
   - $l = 3, \dots, 6$：按 `e3nn/o3/_spherical_harmonics.py` 中基于 `wigner_3j` 耦合生成的精确无极点齐次多项式递推计算 $Y_l \to Y_{l+1}$。
3. **输出归一化（`normalization`）**：
   - `"component"`：保持上述多项式原值，满足 $\|Y_l(\hat{\mathbf{r}})\|_2^2 = 2l + 1$。
   - `"integral"`（默认）：整体除以 $\sqrt{4\pi}$，满足 $\int_{S^2} Y_l^m Y_{l'}^{m'} d\Omega = \delta_{ll'}\delta_{mm'}$ 与 $\sum_m (Y_l^m)^2 = \frac{2l+1}{4\pi}$。
   - `"norm"`：每阶 $l$ 除以 $\sqrt{2l+1}$，满足 $\|Y_l(\hat{\mathbf{r}})\|_2 = 1$。

## 契约与优化提示
- 支持 $0 \le L_{\max} \le 6$（$D \in \{1, 4, 9, 16, 25, 36, 49\}$）。
- 纯笛卡尔多项式完全避免 $\operatorname{atan2}$ 与极点除法，在所有坐标轴极点处均 $C^\infty$ 可微；在 NPU/GPU 上可直接展开为寄存器级无分支多项式计算。
- 与 `M3-L2-02` (`wigner_d_rotation`) 严格共享 `e3nn` 实球谐与 `wigner_D` 约定，满足 $Y_l(R\hat{\mathbf{r}}) = D^{(l)}(R) Y_l(\hat{\mathbf{r}})$ 与宇称反演 $Y_l(-\hat{\mathbf{r}}) = (-1)^l Y_l(\hat{\mathbf{r}})$。
