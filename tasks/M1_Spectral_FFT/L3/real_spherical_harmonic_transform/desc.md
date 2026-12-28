# `M1-L3-05`: `real_spherical_harmonic_transform`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`NVIDIA/torch-harmonics` (`RealSHT` / `InverseRealSHT`, `legpoly`, `clenshaw_curtiss_weights`, `legendre_gauss_weights`)、`SFNO` / `FourCastNet v2` (*Bonev et al., ICML 2023*)、华为 `MindEarth` / `CANN ops-fft`

## 数学定义

与上游 `NVIDIA/torch-harmonics`（`torch_harmonics/sht.py`, `legendre.py`, `quadrature.py`）逐行对齐的全球球面标量场正逆球面谐波变换（`RealSHT` / `InverseRealSHT`）。支持 `equiangular`（Waldvogel 2006 FFT Clenshaw-Curtis 求积及扩展折叠分析）与 `legendre-gauss`（Gauss-Legendre 求积）两种网格，默认采用正交归一化球谐基（`norm="ortho"`, `csphase=True`）：

1. **正向实数 SHT**（`inverse = False`，`leg_weights` 形状 $[M, L, \text{Lat}]$ 与 `RealSHT.weights` 一致，已吸收 $2\pi q_k$ 求积权重）：
   - 沿经度执行前向归一化实数 FFT 并截断至前 $M$ 个纬向波数，若 $\text{Lon}$ 为偶数且保留 Nyquist 波数 $m = \text{Lon}/2$ 则对该频点乘 $0.5$（`_scale_nyquist`）：
     $$
     \hat{f}_{b, c, k, m} = \operatorname{scale\_nyquist}_{0.5}\!\bigl(\operatorname{RFFT}(f, \text{dim}=-1, \text{norm}=\text{"forward"})[..., :M]\bigr)
     $$
   - 转置使纬度轴 `Lat` 连续，与实数基表 `leg_weights[m, l, k]` 执行纯实数缩并：
     $$
     a_{b, c, \ell, m} = \sum_{k=0}^{\text{Lat}-1} \hat{f}_{b, c, m, k}\, \text{leg\_weights}[m, \ell, k]
     $$

2. **逆向实数 ISHT**（`inverse = True`，`leg_weights` 形状 $[M, \text{Lat}, L]$ 与 `InverseRealSHT.pct` 一致，无求积权重且阶数轴 $L$ 连续）：
   - 转置系数后沿阶数 $\ell$ 执行纯实数 Legendre 综合：
     $$
     \hat{g}_{b, c, k, m} = \sum_{\ell=0}^{L-1} a_{b, c, m, \ell}\, \text{leg\_weights}[m, k, \ell]
     $$
   - 对偶数 `nlon` 下保留的 Nyquist 频点乘 $2.0$，显式将 DC（$m=0$）与偶数 Nyquist 频虚部置零，零填充至 $\lfloor \text{nlon}/2 \rfloor + 1$ 后执行 `irfft(..., n=nlon, dim=-1, norm="forward")` 重构实数球面标量场。

## 契约与优化提示
- 满足 $M \le \lfloor \text{Lon}/2 \rfloor + 1$；对于 $\ell < m$ 的上三角无效区，基表严格为零。
- **昇腾 Cube 适配**：前向与逆向基表布局分别将缩并轴 `Lat` 与 `L` 置于末维（stride-1），对实虚部分别执行按波数 $m$ 分组的实数批矩阵乘，天然契合昇腾 AI Core Cube 单元。
- 需支持正向、逆向变换及对 `x`、`leg_weights` 的反向梯度计算。
