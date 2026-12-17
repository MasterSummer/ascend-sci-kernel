# `M1-L4-04`: `vector_spherical_harmonic_transform`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`SFNO` (*Bonev et al., ICML 2023*)、NVIDIA `torch-harmonics`（`RealVectorSHT` / `InverseRealVectorSHT`）、华为 `MindEarth`

## 数学定义

全球球面切向矢量场（如大气经向风 $v_\theta$ 与纬向风 $v_\phi$、海洋表层流场、地磁场）的正逆矢量球面谐波变换（Vector SHT / IVSHT），将切向矢量场 $\mathbf{v}(\theta, \phi) = (v_\theta, v_\phi) \in \mathbb{R}^{B \times C \times 2 \times \text{Lat} \times \text{Lon}}$ 按球面 Helmholtz 正交基分解为球型（Spheroidal / 散度势 $S_{\ell m}$）与环型（Toroidal / 涡度流函数 $T_{\ell m}$）双通道复数谱系数 $\in \mathbb{C}^{B \times C \times 2 \times L \times M}$（以实虚打包 `[..., 2]` 表示），严格保持 $SO(3)$ 旋转协变性。

定义正交归一化矢量球谐基函数（$\ell \ge 1$）：
$$
d_{\ell m}(\theta) = \frac{1}{\sqrt{\ell(\ell+1)}} \frac{\partial \tilde{P}_\ell^m(\cos\theta)}{\partial\theta}, \qquad
c_{\ell m}(\theta) = \frac{1}{\sqrt{\ell(\ell+1)}} \frac{m}{\sin\theta} \tilde{P}_\ell^m(\cos\theta)
$$
将预计算基表打包为实数张量 `v_leg_weights` $\in \mathbb{R}^{2 \times L \times M \times \text{Lat}}$（索引 `0` 存 $d_{\ell m}$，索引 `1` 存 $c_{\ell m}$；正向含 Gauss-Legendre 求积权重 $w_j$，逆向不含权重）：

1. **正向矢量 SHT**（`inverse = False`）：
   - 沿经度轴对 $(v_\theta, v_\phi)$ 执行实数 FFT：$\hat{v} = 2\pi \cdot \operatorname{RFFT}(v, \text{dim}=-1, \text{norm}=\text{"forward"})[..., :M]$；
   - 沿纬度轴执行耦合双通道 Legendre 求积缩并（全部拆分为纯实数 GEMM）：
     $$
     S_{\ell m} = \sum_{j=0}^{\text{Lat}-1} \bigl(d_{\ell m, j} w_j\, \hat{v}_{\theta, j m} - i\, c_{\ell m, j} w_j\, \hat{v}_{\phi, j m}\bigr)
     $$
     $$
     T_{\ell m} = \sum_{j=0}^{\text{Lat}-1} \bigl(i\, c_{\ell m, j} w_j\, \hat{v}_{\theta, j m} + d_{\ell m, j} w_j\, \hat{v}_{\phi, j m}\bigr)
     $$

2. **逆向矢量 IVSHT**（`inverse = True`）：
   - 沿阶数 $\ell$ 执行耦合双通道 Legendre 综合：
     $$
     \hat{v}_{\theta, j m} = \sum_{\ell=0}^{L-1} \bigl(d_{\ell m, j}\, S_{\ell m} - i\, c_{\ell m, j}\, T_{\ell m}\bigr), \qquad
     \hat{v}_{\phi, j m} = \sum_{\ell=0}^{L-1} \bigl(i\, c_{\ell m, j}\, S_{\ell m} + d_{\ell m, j}\, T_{\ell m}\bigr)
     $$
   - 零填充至 $\lfloor \text{Lon}/2 \rfloor + 1$ 后沿经度执行 `irfft(..., n=nlon, norm="forward")` 重构切向矢量场 $(v_\theta, v_\phi)$。

## 契约与优化提示
- 零阶单极子 $\ell = 0$ 无切向矢量谐波，$d_{0,0} = c_{0,0} = 0$；$\ell < m$ 三角区置零。
- **双通道耦合优化**：$S/T$ 与 $v_\theta/v_\phi$ 共享同一组 $(d_{\ell m}, c_{\ell m})$ 基表，将 4 路实数矩阵乘融合为分组批处理 GEMM 可使昇腾 Cube 利用率翻倍并减少基表访存。
- 需支持正逆变换及对 `x`、`v_leg_weights` 的反向传播梯度。
