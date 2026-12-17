# 旗舰主线 1：`M1_Spectral_FFT`（FFT 与谱变换全阶梯设计）

> **主线定位**：打造从底层片上 1D 蝶形 $\rightarrow$ Mixed-Radix 多维变换 $\rightarrow$ Stockham 矩阵化上 Cube/Tensor Core $\rightarrow$ AI4Sci 融合谱算子（FNO / FlashFFTConv / NUFFT / SHT / PME）的完整评测阶梯。  
> **生态价值**：华为 CANN 底层专门建设了 `ops-fft` 算子库，但 `CANN Bench Season 2` 目前对 FFT 类算子为 **0 覆盖**；本主线可直接填补空白并服务 `MindFlow`、`MindEarth`、`MindSPONGE`。

---

## 1. L2 $\rightarrow$ L5 进阶脉络（共 18 题，11 个 P0 + 7 个 P1；按 `CANN Bench` 硬件口径：L2 纯 Vector 蝶形，L3 起引入 Cube 矩阵乘/多维 Tiling）

| 级别 | `op_id` | 算子名 | 细分族 | 优先级 | 硬件优化核心考察点 |
| :-: | :--- | :--- | :--- | :-: | :--- |
| **L2** | `M1-L2-01` | `batched_fft_1d_mixed_radix` | Core_FFT | **P0** | 纯 Vector 科学网格非 2 幂次尺寸（`96/120/144/360/720/1440`）$2^a3^b5^c7^d$ 混合基数分解 |
| **L2** | `M1-L2-02` | `chebyshev_spectral_diff_transform` | NonUniform_Orthogonal | P1 | 纯 Vector 基于 DCT 的 Chebyshev-Gauss-Lobatto 变换与谱微分递推融合（FP64 拓展，暂不做） |
| **L2** | `M1-L2-03` | `batched_fft_1d_small_shared` | Core_FFT | **P0** | 纯 Vector $N\le 1024$ 片上单 Pass（Shared Memory / UB）Radix-2/4 Stockham 蝶形与 Bank Conflict 消除 |
| **L3** | `M1-L3-01` | `batched_rfft_irfft_2d_3d_mixed_radix` | Core_FFT | **P0** | 2D/3D Mixed-Radix RFFT/IRFFT 轴向计算与片上转置融合（PME / 气象 / FNO 公共底座） |
| **L3** | `M1-L3-02` | `stockham_matrix_fft_tensorcore` | Core_FFT | **P0** | Bailey 4-Step / Stockham 矩阵分解把小块 DFT 映射到 **Tensor Core / 昇腾 Cube GEMM** + Twiddle 旋转因子融合 |
| **L3** | `M1-L3-03` | `dct_dst_fast_poisson_solver` | NonUniform_Orthogonal | **P0** | Neumann/Dirichlet 边界 2D/3D DCT-II/DST-I + 频域特征值除法（比 FFT 省一半显存与算力） |
| **L3** | `M1-L3-04` | `fno_2d_spectral_conv` | Neural_Spectral_Fusion | **P0** | **TurboFNO 范式**：RFFT2 + 截断复数 CGEMM + IRFFT2 片上融合，不回写被丢弃的高频分量 |
| **L3** | `M1-L3-05` | `real_spherical_harmonic_transform` | NonUniform_Orthogonal | **P0** | 经度 FFT + 纬度 Legendre 求积融合（`torch-harmonics` / FourCastNet / `MindEarth`） |
| **L3** | `M1-L3-06` | `afno_block_diag_spectral_mlp` | Neural_Spectral_Fusion | P1 | 2D FFT + 频域块对角复数 MLP + 软阈值稀疏化 + IFFT 融合 |
| **L3** | `M1-L3-07` | `wavelet_2d_3d_dwt_wno` | NonUniform_Orthogonal | P1 | 多级 2D/3D DWT/IDWT 滤波器组与子带卷积融合（针对激波/不连续非周期 PDE） |
| **L3** | `M1-L3-08` | `complex_spectral_trunc_mul` | Core_FFT | **P0** | 复数实虚部打包布局、频域低频截断掩码 + 通道复数 CGEMM（Cube+Vector）融合，消除 HBM 反复读写 |
| **L4** | `M1-L4-01` | `flash_fft_long_conv` | Neural_Spectral_Fusion | **P0** | 矩阵分解长序列因果 FFT 卷积（$64\text{K}\sim 4\text{M}$ 碱基对，Evo 2 / HyenaDNA，Tensor Core/Cube 友好） |
| **L4** | `M1-L4-02` | `nufft_2d_3d_kaiser_bessel` | NonUniform_Orthogonal | **P0** | 可微非均匀 FFT Type-1/2（Kaiser-Bessel 核散布 + Oversampled FFT + 反卷积，冷冻电镜/MRI/天文） |
| **L4** | `M1-L4-03` | `fno_3d_spectral_conv` | Neural_Spectral_Fusion | P1 | 3D 体积场截断谱卷积（3D 转置与复数大张量带宽极限） |
| **L4** | `M1-L4-04` | `vector_spherical_harmonic_transform` | NonUniform_Orthogonal | P1 | 球面矢量场双通道耦合 Legendre 变换（全球风场/涡度/散度） |
| **L4** | `M1-L4-05` | `disco_spherical_conv` | NonUniform_Orthogonal | P1 | 球面局部离散-连续卷积（稀疏角核索引访存） |
| **L5** | `M1-L5-01` | `pme_full_bspline_fft_force` | Physics_FFT_Coupled | **P0** | 完整 PME 长程静电：3D B-spline 电荷散布（原子写）+ 3D RFFT + 倒空间能量 + 3D IRFFT + 原子力插值 |
| **L5** | `M1-L5-02` | `batched_fft_3d_fp64_high_precision` | Core_FFT | P1 | 量子化学 DFT / DNS 刚需的 FP64 3D 复数 FFT（严格 ULP 误差 + 极致带宽） |

---

## 2. FFT 主线评测参考建议（非强制，预留对接华为 `CANN Bench`）

> 以下条目仅作参考建议，未来接入华为官方 `CANN Bench` 时可按需作为可选插件启用；完整通用建议见 [`evaluation_guidelines.md`](./evaluation_guidelines.md)。

1. **建议区分“底层原语”与“融合应用”的防透传口径**：
   * 底层变换题（L1–L3 `Core_FFT`）：建议不直接调用 `torch.fft.*` / `cufftExec*` / `aclnnFft*` 充当提交代码（可作性能对照基线）；
   * 融合应用题（L3–L5 Fusion）：重点考察片上缓存融合以削减 HBM 流量。
2. **可选数值与物理性质校验**：
   * 除常规 `atol/rtol/ULP` 外，可选叠加 **Parseval 能量守恒校验**与 **正逆变换往返误差**（$\|\text{IFFT}(\text{FFT}(x)) - x\|_\infty$）。
3. **测例形状设计建议（Public vs Hidden）**：
   * 建议在 Hidden Cases 中混入 **非 2 幂次尺寸**（如 `96`, `120`, `180`, `360`, `720`）与非方阵（如 `181×360`、`721×1440`），降低硬编码风险。
