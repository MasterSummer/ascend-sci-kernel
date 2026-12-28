# `M1-L4-04`: `vector_spherical_harmonic_transform`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`NVIDIA/torch-harmonics` (`RealVectorSHT` / `InverseRealVectorSHT`, `dlegpoly`)、`SFNO` (*Bonev et al., ICML 2023*)、华为 `MindEarth`

## 数学定义

与上游 `NVIDIA/torch-harmonics`（`torch_harmonics/sht.py` 中 `RealVectorSHT` / `InverseRealVectorSHT` 与 `legendre.py` 中无奇点 `dlegpoly`）逐行对齐的全球球面切向矢量场正逆矢量球面谐波变换。将切向矢量场 $\mathbf{v}(\theta, \phi) = (v_\theta, v_\phi) \in \mathbb{R}^{B \times C \times 2 \times \text{Lat} \times \text{Lon}}$ 分解为球型（Spheroidal $\hat{s}_\ell^m$）与环型（Toroidal $\hat{t}_\ell^m$）复数谱系数 $\in \mathbb{C}^{B \times C \times 2 \times L \times M}$（以实虚打包 `[..., 2]` 表示）。

上游采用无极点奇异性的递推导数表 $\text{dpct}[0] = \partial_\theta P_\ell^m(\cos\theta)$ 与 $\text{dpct}[1] = \frac{m}{\sin\theta} P_\ell^m(\cos\theta)$（通过 $P_{\ell+1}^{m\pm 1}$ 线性组合计算，在 $\theta \in \{0, \pi\}$ 处完全有限）：

1. **正向矢量 SHT**（`inverse = False`，`v_leg_weights` 形状 $[2, M, L, \text{Lat}]$ 与 `RealVectorSHT.weights` 一致：已乘入 $2\pi q_k / (\ell(\ell+1))$ 且 `w[1]` 取反号）：
   - 沿经度执行 `rfft(..., dim=-1, norm="forward")[..., :M]` 并对偶数 `Lon` 的 Nyquist 频点乘 $0.5$，转置使 `Lat` 连续；
   - 分别与 `w[0]`、`w[1]` 做纯实数纬度缩并得 $y_0 = (x_0, x_1)$、$y_1 = (z_0, z_1)$，按 `RealVectorSHT._analyze` 精确耦合：
     $$
     s_{\text{re}} = x_{0,\text{re}} - z_{1,\text{im}},\quad s_{\text{im}} = x_{0,\text{im}} + z_{1,\text{re}},\quad
     t_{\text{re}} = -z_{0,\text{im}} - x_{1,\text{re}},\quad t_{\text{im}} = z_{0,\text{re}} - x_{1,\text{im}}
     $$

2. **逆向矢量 IVSHT**（`inverse = True`，`v_leg_weights` 形状 $[2, M, \text{Lat}, L]$ 与 `InverseRealVectorSHT.dpct` 一致：无 $1/(\ell(\ell+1))$ 缩放且 `w[1]` 为正）：
   - 转置谱系数使 $L$ 连续，分别与 `w[0]`、`w[1]` 做纯实数阶数缩并得 $y_0 = (x_0, x_1)$、$y_1 = (z_0, z_1)$，执行相同 4 路实数耦合公式重构 $(\hat{v}_\theta, \hat{v}_\phi)$；
   - 对偶数 `nlon` 下保留的 Nyquist 频点乘 $2.0$，显式将 DC 与偶数 Nyquist 虚部置零，零填充至 $\lfloor \text{nlon}/2 \rfloor + 1$ 后执行 `irfft(..., n=nlon, dim=-1, norm="forward")` 重构切向矢量场 $(v_\theta, v_\phi)$。

## 契约与优化提示
- 零阶单极子 $\ell = 0$ 无切向矢量谐波，`dpct[:, :, 0, :] = 0`；$\ell < m$ 三角区置零；正逆变换严格满足带限恒等还原与加权矢量 Parseval 定理（权重 $\ell(\ell+1)$）。
- **双通道耦合与昇腾 Cube 优化**：`v_leg_weights` 将缩并轴置于末维（stride-1），4 路实数缩并完全避免 `DT_COMPLEX64` BatchMatMul，兼容昇腾 CANN 8.3。
- 需支持正逆变换及对 `x`、`v_leg_weights` 的反向传播梯度。
