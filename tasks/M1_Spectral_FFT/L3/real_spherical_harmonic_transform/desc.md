# `M1-L3-05`: `real_spherical_harmonic_transform`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`SFNO` / `FourCastNet v2` (*Bonev et al., ICML 2023*)、NVIDIA `torch-harmonics`、华为 `MindEarth` / `CANN ops-fft`

## 数学定义

全球球面标量场 $f(\theta, \phi) \in \mathbb{R}^{B \times C \times \text{Lat} \times \text{Lon}}$ 的实数球面谐波正逆变换（Real SHT / ISHT），将球面网格上的标量场分解为正交归一化球谐系数 $a_{\ell m} \in \mathbb{C}^{B \times C \times L \times M}$（以实虚打包 `[..., 2]` 存储），彻底消除经纬网格在南北两极的坐标奇点。记球谐基 $Y_\ell^m(\theta, \phi) = \tilde{P}_\ell^m(\cos\theta)\, e^{i m \phi}$ 满足 $\int_{-1}^1 \tilde{P}_\ell^m(u) \tilde{P}_{\ell'}^m(u)\, du = \frac{1}{2\pi}\delta_{\ell\ell'}$：

1. **正向实数 SHT**（`inverse = False`）：
   - 经度方向实数 FFT 截断至前 $M$ 个纬向波数：
     $$
     \hat{f}_{b, c, j, m} = \frac{2\pi}{\text{Lon}} \sum_{k=0}^{\text{Lon}-1} f_{b, c, j, k}\, e^{-2\pi i m k / \text{Lon}}, \qquad 0 \le m < M
     $$
   - 纬度方向 Gauss-Legendre 求积缩并（`leg_weights` 形状 $[L, M, \text{Lat}]$ 存 $\tilde{P}_\ell^m(\cos\theta_j)\, w_j$）：
     $$
     a_{b, c, \ell, m} = \sum_{j=0}^{\text{Lat}-1} \hat{f}_{b, c, j, m}\, \text{leg\_weights}[\ell, m, j]
     $$

2. **逆向实数 ISHT**（`inverse = True`）：
   - 纬度方向 Legendre 综合（`leg_weights` 存无权重的 $\tilde{P}_\ell^m(\cos\theta_j)$）：
     $$
     \hat{g}_{b, c, j, m} = \sum_{\ell=0}^{L-1} a_{b, c, \ell, m}\, \text{leg\_weights}[\ell, m, j]
     $$
   - 零填充至 $\lfloor \text{Lon}/2 \rfloor + 1$ 后沿经度方向执行 `irfft(..., n=nlon, norm="forward")` 重构实数球面场 $f \in \mathbb{R}^{B \times C \times \text{Lat} \times \text{Lon}}$。

## 契约与优化提示
- 满足 $M \le \lfloor \text{Lon}/2 \rfloor + 1$；对于 $\ell < m$ 的无效三角区，`leg_weights[l, m, :] = 0`。
- **昇腾 Cube 适配**：纬度方向 Legendre 缩并是对实虚部分别执行的批处理实数矩阵乘（按纬向波数 $m$ 分组 GEMM），天然适配昇腾 AI Core Cube 单元；经度方向混合基 RFFT（如 $360, 720, 1440$）由 Vector 单元流水协同。
- 需支持正向、逆向变换及对 `x`、`leg_weights` 的反向梯度计算。
