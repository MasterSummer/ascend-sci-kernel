# `M3-L1-01`: `radial_bessel_cutoff_basis`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L1`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：DimeNet (*ICLR 2020*)、MACE (*NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)、EquiformerV2 (*ICLR 2024*)

## 数学定义

将 3D 原子图中的成对边距离 $r_e \ge 0$（$e = 0, \dots, E-1$）映射为带有 $C^2$ 光滑多项式截断包络的径向基展开（支持球贝塞尔基 `"bessel"` 与高斯径向基 `"gaussian"`），用于所有 3D 等变原子图网络的径向前置编码。

给定边距离向量 $r \in \mathbb{R}_{\ge 0}^{E}$、径向基参数 $\theta \in \mathbb{R}^{K}$（Bessel 模式下为频率 $b_k$，默认 $b_k = \frac{(k+1)\pi}{r_c}$；Gaussian 模式下为径向中心 $\mu_k \in [0, r_c]$），截断半径 $r_c > 0$，多项式阶数 $p \ge 2$：

1. **光滑多项式截断包络**（DimeNet / MACE $C^2$ 截断）：令 $x_e = \operatorname{clip}(r_e / r_c, 0, 1)$，掩码 $m_e = \mathbb{I}(r_e < r_c)$：
   $$
   f_{\text{env}}(r_e) = m_e \cdot \left(1 - \frac{(p+1)(p+2)}{2} x_e^p + p(p+2) x_e^{p+1} - \frac{p(p+1)}{2} x_e^{p+2}\right)
   $$
   该包络在 $r = 0$ 处满足 $f_{\text{env}}(0) = 1$，在截断处 $r = r_c$ 处满足 $f_{\text{env}}(r_c) = f'_{\text{env}}(r_c) = f''_{\text{env}}(r_c) = 0$，确保基于能量求导的原子力与应力在截断边界连续光滑。

2. **径向基函数 $B_k(r_e)$**：
   - `"bessel"`（零阶球贝塞尔径向基，使用 $\operatorname{sinc}$ 消除 $r=0$ 奇点）：
     $$
     B_k(r_e) = \sqrt{\frac{2}{r_c}} \cdot \frac{\sin(b_k r_e)}{r_e} = \sqrt{\frac{2}{r_c}} \, b_k \, \operatorname{sinc}\!\left(\frac{b_k r_e}{\pi}\right)
     $$
   - `"gaussian"`（高斯径向基，宽度系数 $\gamma > 0$）：
     $$
     B_k(r_e) = \exp\!\left(-\gamma (r_e - \mu_k)^2\right)
     $$

3. **融合输出** $\text{out} \in \mathbb{R}^{E \times K}$：
   $$
   \text{out}_{e, k} = B_k(r_e) \cdot f_{\text{env}}(r_e)
   $$

## 契约与优化提示
- $r_e \ge r_c$ 时输出严格为 $0$，且先截断 $x_e \le 1$ 可避免 $x_e^{p+2}$ 在半精度（FP16/BF16）下溢出。
- 将 `sinc` / `exp` 与多项式包络计算融合在单 Pass 向量核中，可避免中间 `[E]` 与 `[E, K]` 边张量的多次 HBM 往返。
- 需支持对 `r` 与 `basis_params` 的前向与反向梯度计算。
