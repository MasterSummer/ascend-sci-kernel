# `M3-L2-01`: `spherical_harmonics_3d`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L2`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Tensor Field Networks (*Thomas et al., 2018*)、MACE (*NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)、NVIDIA cuEquivariance、EquiTriton

## 数学定义

将 3D 边方向矢量 $\mathbf{r}_e = (x_e, y_e, z_e) \in \mathbb{R}^3$（$e = 0, \dots, E-1$）投影至阶数 $l = 0, 1, \dots, L_{\max}$（最高 $L_{\max} = 6$）的**实球谐函数基（Real Spherical Harmonics）** $Y_l^m(\hat{\mathbf{r}}_e)$，输出维度为 $D = (L_{\max} + 1)^2$，按 $l = 0, \dots, L_{\max}$、每阶内部按 $m = -l, \dots, 0, \dots, +l$ 顺序拼接。

1. **单位化**：对非零向量 $\hat{\mathbf{r}} = \mathbf{r} / \|\mathbf{r}\|_2 = (\hat{x}, \hat{y}, \hat{z})$；当 $\|\mathbf{r}\|_2 = 0$ 时，定义 $Y_0^0 = c_0$ 且对所有 $l \ge 1$ 有 $Y_l^m = 0$。
2. **无极点奇异性多项式展开**：
   令方位角齐次多项式 $C_m(\hat{x}, \hat{y}) = \operatorname{Re}((\hat{x} + i\hat{y})^m)$、$S_m(\hat{x}, \hat{y}) = \operatorname{Im}((\hat{x} + i\hat{y})^m)$，满足递推：
   $$
   C_0 = 1,\; S_0 = 0, \qquad C_m = \hat{x} C_{m-1} - \hat{y} S_{m-1}, \qquad S_m = \hat{y} C_{m-1} + \hat{x} S_{m-1}
   $$
   令约化无符号连带勒让德多项式 $\bar{P}_l^m(\hat{z}) = P_l^m(\hat{z}) / (1 - \hat{z}^2)^{m/2}$，满足递推：
   $$
   \bar{P}_m^m(\hat{z}) = (2m-1)!!, \qquad \bar{P}_{m+1}^m(\hat{z}) = (2m+1)\hat{z}\bar{P}_m^m(\hat{z})
   $$
   $$
   (l - m)\bar{P}_l^m(\hat{z}) = (2l - 1)\hat{z}\bar{P}_{l-1}^m(\hat{z}) - (l + m - 1)\bar{P}_{l-2}^m(\hat{z})
   $$
   实球谐基为：
   $$
   Y_l^m(\hat{\mathbf{r}}) = s_l \cdot N_l^{|m|} \cdot \bar{P}_l^{|m|}(\hat{z}) \cdot
   \begin{cases}
   \sqrt{2}\, S_{|m|}(\hat{x}, \hat{y}), & m < 0 \\
   1, & m = 0 \\
   \sqrt{2}\, C_m(\hat{x}, \hat{y}), & m > 0
   \end{cases}
   $$
   其中 $N_l^m = \sqrt{\frac{2l+1}{4\pi}\frac{(l-m)!}{(l+m)!}}$，归一化因子 $s_l$ 由 `normalization` 控制：
   - `"integral"`：$s_l = 1$（满足 $\int_{S^2} Y_l^m Y_{l'}^{m'} d\Omega = \delta_{ll'}\delta_{mm'}$，$\sum_m (Y_l^m)^2 = \frac{2l+1}{4\pi}$）
   - `"component"`：$s_l = \sqrt{4\pi}$（e3nn 默认，满足 $\sum_m (Y_l^m)^2 = 2l + 1$）
   - `"norm"`：$s_l = \sqrt{\frac{4\pi}{2l+1}}$（满足 $\|Y_l(\hat{\mathbf{r}})\|_2 = 1$）

## 契约与优化提示
- 支持 $0 \le L_{\max} \le 6$（$D \in \{1, 4, 9, 16, 25, 36, 49\}$）。
- 纯多项式递推完全避免 $\operatorname{atan2}$ 与 $\sin\theta = 0$ 极点除法，在南北极 $\hat{\mathbf{r}} = (0, 0, \pm 1)$ 处依然 $C^\infty$ 可微；在 NPU/GPU 上可直接展开为寄存器级无分支多项式计算。
- 严格满足 $SO(3)$ 旋转等变性 $Y_l(R\hat{\mathbf{r}}) = D^{(l)}(R) Y_l(\hat{\mathbf{r}})$ 与宇称反演 $Y_l(-\hat{\mathbf{r}}) = (-1)^l Y_l(\hat{\mathbf{r}})$。
