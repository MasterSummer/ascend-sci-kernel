# ASK 算子重要性与跨库复现频次权威背书报告（82 题全量量化）

> **生成时间**：`2026-12-29` · **统计范围**：ASK `v1.1` 全部 **82 道昇腾原生主线算子**（[operators_v2.csv](../catalog/operators_v2.csv)）  
> **核心逻辑**：为什么从几十个 AI4Sci 开源仓库查重最后收敛到 82 道算子？因为不同学科、不同大厂、不同顶刊模型在底层高度收敛于同一批**高频复现的“数学母算子”**。统计每个算子在多少个独立开源库/模型/定制核库中反复出现（**Cross-Ecosystem Recurrence**），就是证明“选对题、基准有价值”的最硬证据。

---

## 一、一页式核心背书总览（可直接用于论文 / 汇报）

| 量化背书指标 | 实测数值 | 占比 / 口径说明 |
| :--- | --: | :--- |
| **独立主线算子数（Strict Dedup）** | **82 道** | 覆盖 M1–M5 五大数学范式（+5 道 FP64 拓展，4,100 测例），0 通用 DL 水分 |
| **跨生态总复现人次** | **443 次** | 跨越 **186** 个独立开源库 / 顶刊模型 / 科学基准收敛而来 |
| **单算子平均跨库复现次数** | **5.40 个库/题** | 中位数 **5.0** 个库/题，最高单算子横跨 **11** 个独立库/模型 |
| **在 $\ge 4$ 个独立库/模型中复现** | **80 / 82 道** | **97.6%** 为跨模型共享算子，非单一小众模型定制 |
| **在 $\ge 5$ 个独立库/模型中复现** | **61 / 82 道** | **74.4%** 为高复用跨生态支柱算子 |
| **大厂/社区已手写底层定制核实证** | **57 / 82 道** | **69.5%** 已被 NVIDIA / Microsoft / Meta / OpenMM / 华为等投入手写 CUDA/Triton/AscendC 核 |
| **锁定真实 GitHub Issue 痛点** | **14 / 82 道** | **17.1%** 直接锚定 `Ascend/pytorch` / `pytorch` / `fairchem` / `neuraloperator` / `Protenix` / `torch-harmonics` 等真实 Issue |
| **源码级 1:1 上游对拍（`provenance.yaml`）** | **48 / 82 道** | **58.5%** 锁定 40 位 Commit SHA，本机 FP64 对拍中位误差 `1.87e-16` |
| **综合重要性分级** | **Tier-S: 50 · Tier-A: 32 · Tier-B: 0** | **100.0%** 达到 Tier-S / Tier-A 核心级 |

---

## 二、Top-25 跨库复现频次最高「母算子支柱」排行榜

> 以下 25 道算子每道均在 **5 至 11 个独立模型 / 开源库 / 定制核框架**中反复出现，代表整个 AI4Sci 的算力绝对命脉：

| 排名 | 编号 | 算子名 | 跨库复现数 | 出现的独立库 / 模型 / 基准清单 | 大厂已手写底层核实证 | 实时引用 / PyPI 月下载 |
| :-: | :--- | :--- | :-: | :--- | :--- | :--- |
| **1** | `M4-L4-02` | `triangle_self_attention` | **11** | AlphaFold 2, OpenFold, AlphaFold 3, Boltz-1/2, Protenix, Chai-1, Microsoft DeepSpeed4Science, NVIDIA cuEquivariance, FastFold, MindSPONGE, VitaKernels | DeepSpeed4Science CUDA, NVIDIA cuEquivariance CUDA, Protenix/Boltz Triton (#379) | 53,333引 / — |
| **2** | `M4-L4-01` | `triangle_multiplicative_update` | **10** | AlphaFold 2, OpenFold, AlphaFold 3, Boltz-1/2, Protenix, Chai-1, NVIDIA cuEquivariance, GPU MODE BioML, MindSPONGE, VitaKernels | NVIDIA cuEquivariance CUDA, GPU MODE TriMul Triton, Boltz/Protenix Triton | 53,333引 / — |
| **3** | `M4-L3-02` | `outer_product_mean` | **8** | AlphaFold 2, OpenFold, AlphaFold 3, Boltz-1/2, Protenix, FastFold, MindSPONGE, VitaKernels | OpenFold/FastFold CUDA, Boltz Triton | 53,333引 / — |
| **4** | `M4-L4-03` | `invariant_point_attention` | **8** | AlphaFold 2, OpenFold, RFdiffusion (Nature'23), FrameDiff, FrameFlow, FastFold, MindSPONGE, VitaKernels | FastFold CUDA, OpenFold, MindSPONGE | 53,333引 / — |
| **5** | `M3-L2-01` | `spherical_harmonics_3d` | **8** | e3nn, NVIDIA cuEquivariance, Intel EquiTriton, OpenEquivariance, MACE, NequIP, FAIRChem, DiffDock | NVIDIA cuEquivariance CUDA, Intel EquiTriton, OpenEquivariance CUDA | 703引 / 651,574/月 |
| **6** | `M3-L4-01` | `cg_channelwise_tensor_product` | **8** | e3nn, NVIDIA cuEquivariance, OpenEquivariance, MACE, NequIP, Allegro, DiffDock, MindChemistry | NVIDIA cuEquivariance CUDA, OpenEquivariance CUDA, Symmetrix C++ | 703引 / 651,574/月 |
| **7** | `M2-L3-01` | `batched_laplacian_autodiff` | **8** | PINNs, TorchPhysics, SciKernelBench, DeepXDE, NVIDIA PhysicsNeMo, MindFlow, Deep Ritz, pytorch#91469 | SciKernelBench, NVIDIA PhysicsNeMo | 452引 / 195/月 |
| **8** | `M1-L3-01` | `batched_rfft_irfft_2d_3d_mixed_radix` | **8** | neuraloperator (FNO), FourCastNet, torch-pme, OpenMM PME, gpu4pyscf, cuFFT, CANN ops-fft, Metal-Sci | NVIDIA cuFFT, Huawei CANN ops-fft, gpu4pyscf CUDA | — / — |
| **9** | `M5-L2-03` | `segmented_scatter_reduce` | **8** | PyTorch Geometric (24k★), torch-scatter, GraphCast, MACE, NequIP, MeshGraphNets, NVIDIA PhysicsNeMo, neuraloperator (GINO#733) | torch-scatter CUDA, PyG CUDA, NVIDIA nvalchemiops | — / — |
| **10** | `M1-L3-04` | `fno_2d_spectral_conv` | **7** | neuraloperator, TurboFNO (SC'25), NVIDIA PhysicsNeMo, DeepKernelBench, MindFlow, GINO, The Well | TurboFNO CUDA, NVIDIA PhysicsNeMo | 7,534引 / 10,081/月 |
| **11** | `M1-L2-01` | `batched_fft_1d_mixed_radix` | **7** | FourCastNet, OpenMM PME, MindSPONGE, cuFFT, CANN ops-fft, torch-pme, Metal-Sci | NVIDIA cuFFT, Huawei CANN ops-fft, OpenMM CUDA | — / — |
| **12** | `M2-L1-01` | `pinn_activation_deriv_fused` | **7** | PINNs, SIREN, TorchPhysics, DeepXDE, MindFlow, NVIDIA PhysicsNeMo, PirateNet | NVIDIA PhysicsNeMo, MindFlow | — / — |
| **13** | `M3-L1-01` | `radial_bessel_cutoff_basis` | **7** | DimeNet, MACE, NequIP, Allegro, FAIRChem (EquiformerV2), TorchMD-Net, DeePMD | NVIDIA cuEquivariance, NNPOps CUDA | — / — |
| **14** | `M5-L2-02` | `dft_d3_bj_dispersion_correction` | **6** | dftd3/tad-dftd3, NVIDIA nvalchemi-toolkit-ops, MACE-D3, TorchSim, FAIRChem, s-dftd3 | NVIDIA nvalchemiops CUDA, torch-dftd CuPy | 66,509引 / 3,126/月 |
| **15** | `M4-L3-01` | `attention_with_pair_bias` | **6** | AlphaFold 3, Boltz-1/2, Protenix, Chai-1, NVIDIA cuEquivariance, VitaKernels | NVIDIA cuEquivariance CUDA, Boltz/Protenix Triton | 21,409引 / 31,526/月 |
| **16** | `M1-L3-08` | `complex_spectral_trunc_mul` | **6** | neuraloperator (FNO), TurboFNO (SC'25), NVlabs FourCastNet, FlashFFTConv, torch-pme, PhysicsNeMo | TurboFNO CUDA, FlashFFTConv CUDA | 7,534引 / 10,081/月 |
| **17** | `M3-L5-01` | `equivariant_mp_force_backward` | **6** | MACE, NequIP, Meta FAIRChem/UMA, Allegro, TorchSim, MindChemistry | NVIDIA cuEquivariance CUDA, OpenEquivariance CUDA, Symmetrix | 2,095引 / 175,207/月 |
| **18** | `M3-L4-02` | `cg_fully_connected_tp_conv` | **6** | e3nn, NVIDIA cuEquivariance, OpenEquivariance, NequIP, DiffDock, MACE | NVIDIA cuEquivariance CUDA, OpenEquivariance CUDA | 703引 / 651,574/月 |
| **19** | `M2-L3-02` | `batched_jacobian_autodiff` | **6** | TorchPhysics, SciKernelBench, DeepXDE, NVIDIA PhysicsNeMo, MindFlow, pytorch#176077 | SciKernelBench | 452引 / 195/月 |
| **20** | `M2-L3-07` | `time_dependent_burgers_heat_residual` | **6** | PINNs, TorchPhysics, SciKernelBench, DeepXDE, MindFlow, NVIDIA PhysicsNeMo | SciKernelBench, MindFlow | 452引 / 195/月 |
| **21** | `M2-L3-09` | `batched_spatial_gradient_jvp` | **6** | PINNs, TorchPhysics, SciKernelBench, DeepXDE, MindFlow, NVIDIA PhysicsNeMo | SciKernelBench, MindFlow | 452引 / 195/月 |
| **22** | `M2-L4-01` | `pinn_navier_stokes_residual` | **6** | PINNs, Huawei MindFlow, NVIDIA PhysicsNeMo, TorchPhysics, SciKernelBench, DeepXDE | SciKernelBench, MindFlow | 452引 / 195/月 |
| **23** | `M1-L4-01` | `flash_fft_long_conv` | **6** | FlashFFTConv, Evo 2 (Nature'26), HyenaDNA, StripedHyena-2, HazyResearch Safari, VitaKernels | FlashFFTConv CUDA | 70引 / — |
| **24** | `M1-L5-01` | `pme_full_bspline_fft_force` | **6** | lab-cosmo/torch-pme, OpenMM, openmm/NNPOps, Huawei MindSPONGE, NVIDIA nvalchemi-toolkit-ops, TorchSim | OpenMM CUDA, NNPOps CUDA, MindSPONGE CUDA/Ascend, NVIDIA nvalchemiops | 54引 / 3,179/月 |
| **25** | `M1-L4-02` | `nufft_2d_3d_kaiser_bessel` | **6** | TorchKbNufft, cuFINUFFT, CryoDRGN, fastMRI, DeepInverse, Radio VLBI | cuFINUFFT CUDA, FINUFFT C++ | 24引 / 5,438/月 |

---

## 三、按五大数学范式（M1–M5）汇总的跨库复现与大厂手写核覆盖

| 数学范式 | 主线算子数 | 平均跨库复现数 | $\ge 4$ 库复现占比 | 已有大厂/定制核实证 | Tier-S 支柱题数 | 源码 1:1 对拍 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`M1_Spectral_FFT`** | **18** | **5.50** | 18/18 (100%) | 14/18 (78%) | **12** | 9/18 (50%) |
| **`M2_Autodiff_PDE_PINN`** | **21** | **5.14** | 21/21 (100%) | 6/21 (29%) | **10** | 12/21 (57%) |
| **`M3_Equivariant_Tensor`** | **13** | **5.62** | 13/13 (100%) | 12/13 (92%) | **10** | 8/13 (62%) |
| **`M4_HighDim_SciAttention`** | **15** | **5.73** | 13/15 (87%) | 12/15 (80%) | **9** | 11/15 (73%) |
| **`M5_Mesh_Particle_Sparse`** | **15** | **5.13** | 15/15 (100%) | 13/15 (87%) | **9** | 8/15 (53%) |

---

## 四、对外汇报 / 论文可直接引用的三段式论证话术

1. **为什么 50+ AI4Sci 仓库收敛为 82 道算子（必要性论证）**：我们系统调研了跨越 6 大科学学科的 32 个锁 SHA 主流生产仓库（累计 69,884★）及 6 大已有科学/NPU 基准，剔除已被华为 `CANN Bench Season 2` 覆盖的通用 DL 层并将同算子多尺寸变体统一收口进 `cases.yaml` 后，收敛出 **82 道严格去重的昇腾原生 AI4Sci 算子**。实测统计显示，这 82 道算子在独立库与模型中的总复现达 **443 次**（均值 **5.40 个独立库/题**，**97.6%** 在 $\ge 4$ 个独立库/模型中反复出现），最高如 `triangle_self_attention`、`triangle_multiplicative_update`、`segmented_scatter_reduce`、`spherical_harmonics_3d`、`batched_laplacian_autodiff` 均横跨 **8–11 个独立开源项目与大厂框架**——说明它们是 AI4Sci 真正的计算“最大公约数”。
2. **为什么这些算子确实是性能瓶颈而非纸面公式（重要性论证）**：82 道主线算子中，**57/82（69.5%）** 已有 NVIDIA（`cuEquivariance`/`torch-harmonics`/`cuFFT`/`Warp`/`nvalchemiops`）、Microsoft（`DeepSpeed4Science`）、OpenMM（`NNPOps`）、华为（`MindSPONGE`/`CANN ops-fft`）或社区（`Deepwave`/`TorchANI cuaev`/`FlashFFTConv`/`OpenEquivariance`/`PyKeOps`）投入大量工程人力手写 CUDA/C++/Triton 定制核，且 **96.9%+** 包含训练反向或二阶自动微分需求；而这些定制核在华为昇腾 NPU 上普遍缺失，形成了真实的 10×–100× 优化空白。
3. **为什么选出的库真的是领域内天天在用（反水分论证）**：通过自动化验活脚本 [`scripts/audit_upstream_usage.py`](../scripts/audit_upstream_usage.py) 实时核验，入选核心库不仅拥有 **15 万+ OpenAlex 实测学术引用**，更具备极高的 **PyPI 近 30 天真实下载量**（如 `torchsde` 196 万/月、`torchdiffeq` 96.8 万/月、`e3nn` 65.2 万/月、`nnunetv2` 23.4 万/月、`mace-torch` 17.5 万/月、`torch-harmonics` 8.3 万/月、`fairchem-core` 6.5 万/月、`scvi-tools` 5.3 万/月、`boltz` 3.2 万/月、`deepwave` 3.1 万/月、`geomloss` 2.9 万/月），彻底排除了“发完论文就无人维护的玩具代码”。

---

## 五、全量 82 题《跨库复现频次 × 大厂手写核 × 重要性分级》完整审计表

| 编号 | 算子名 | 级 | 复现库数 | 综合分级 | 出现的独立开源库 / 模型 / 基准 | 已有定制核 / Issue 实证 |
| :--- | :--- | :-: | :-: | :---: | :--- | :--- |
| `M1-L2-01` | `batched_fft_1d_mixed_radix` | L2 | **7** | Tier-S 母算子支柱 | FourCastNet, OpenMM PME, MindSPONGE, cuFFT, CANN ops-fft, torch-pme, Metal-Sci | NVIDIA cuFFT, Huawei CANN ops-fft, OpenMM CUDA |
| `M1-L2-03` | `batched_fft_1d_small_shared` | L2 | **6** | Tier-S 母算子支柱 | neuraloperator (FNO), NVIDIA torch-harmonics, cuFFT, CANN ops-fft, Metal-Sci, FlashFFTConv | NVIDIA cuFFT, Huawei CANN ops-fft, FlashFFTConv CUDA |
| `M1-L3-01` | `batched_rfft_irfft_2d_3d_mixed_radix` | L3 | **8** | Tier-S 母算子支柱 | neuraloperator (FNO), FourCastNet, torch-pme, OpenMM PME, gpu4pyscf, cuFFT, CANN ops-fft, Metal-Sci | NVIDIA cuFFT, Huawei CANN ops-fft, gpu4pyscf CUDA |
| `M1-L3-02` | `stockham_matrix_fft_tensorcore` | L3 | **5** | Tier-A 领域核心核 | FlashFFTConv, Evo 2, CANN ops-fft, Monarch/Bailey FFT, TurboFNO | FlashFFTConv CUDA, Huawei CANN ops-fft (Cube), TurboFNO CUDA |
| `M1-L3-03` | `dct_dst_fast_poisson_solver` | L3 | **5** | Tier-A 领域核心核 | MindFlow, PhiFlow, JAX-CFD, SciPy/PyTorch Spectral CFD, Berkeley 13 Dwarfs | NVIDIA cuFFT (DCT), MindFlow |
| `M1-L3-04` | `fno_2d_spectral_conv` | L3 | **7** | Tier-S 母算子支柱 | neuraloperator, TurboFNO (SC'25), NVIDIA PhysicsNeMo, DeepKernelBench, MindFlow, GINO, The Well | TurboFNO CUDA, NVIDIA PhysicsNeMo |
| `M1-L3-05` | `real_spherical_harmonic_transform` | L3 | **5** | Tier-S 母算子支柱 | NVIDIA torch-harmonics, SFNO (FourCastNet v2), NVIDIA PhysicsNeMo, MindEarth, Makani | NVIDIA torch-harmonics |
| `M1-L3-06` | `afno_block_diag_spectral_mlp` | L3 | **5** | Tier-A 领域核心核 | NVlabs FourCastNet, NVIDIA PhysicsNeMo, DeepKernelBench, MindEarth, Makani | NVIDIA PhysicsNeMo, FourCastNet |
| `M1-L3-07` | `wavelet_2d_3d_dwt_wno` | L3 | **4** | Tier-A 领域核心核 | WNO, WDNO (ICLR'25), PyTorch Wavelets, Seismic/Astro Imaging | PyTorch Wavelets |
| `M1-L3-08` | `complex_spectral_trunc_mul` | L3 | **6** | Tier-S 母算子支柱 | neuraloperator (FNO), TurboFNO (SC'25), NVlabs FourCastNet, FlashFFTConv, torch-pme, PhysicsNeMo | TurboFNO CUDA, FlashFFTConv CUDA |
| `M1-L3-09` | `batched_stft_istft_windowed` | L3 | **5** | Tier-A 领域核心核 | PyTorch Audio/Spectral, Ascend/pytorch#194, Seismic FWI/EEG, DeepInverse, SciPy Signal | NVIDIA cuFFT, Ascend CANN (Gap #194) |
| `M1-L3-10` | `differentiable_radon_fbp_ct` | L3 | **5** | Tier-A 领域核心核 | DeepInverse (deepinv), torch-radon, FBPConvNet, ASTRA Toolbox, ODL/Tomosipo | torch-radon CUDA, ASTRA CUDA |
| `M1-L4-01` | `flash_fft_long_conv` | L4 | **6** | Tier-S 母算子支柱 | FlashFFTConv, Evo 2 (Nature'26), HyenaDNA, StripedHyena-2, HazyResearch Safari, VitaKernels | FlashFFTConv CUDA |
| `M1-L4-02` | `nufft_2d_3d_kaiser_bessel` | L4 | **6** | Tier-S 母算子支柱 | TorchKbNufft, cuFINUFFT, CryoDRGN, fastMRI, DeepInverse, Radio VLBI | cuFINUFFT CUDA, FINUFFT C++ |
| `M1-L4-03` | `fno_3d_spectral_conv` | L4 | **5** | Tier-S 母算子支柱 | neuraloperator (3D-FNO), NVIDIA PhysicsNeMo, MindFlow, TurboFNO, The Well | TurboFNO CUDA, NVIDIA PhysicsNeMo |
| `M1-L4-04` | `vector_spherical_harmonic_transform` | L4 | **4** | Tier-S 母算子支柱 | NVIDIA torch-harmonics, SFNO (FourCastNet v2), NVIDIA PhysicsNeMo, Makani | NVIDIA torch-harmonics |
| `M1-L4-05` | `disco_spherical_conv` | L4 | **4** | Tier-S 母算子支柱 | NVIDIA torch-harmonics, DISCO (ICLR'23), NVIDIA PhysicsNeMo, Makani | NVIDIA torch-harmonics (disco_cuda) |
| `M1-L5-01` | `pme_full_bspline_fft_force` | L5 | **6** | Tier-S 母算子支柱 | lab-cosmo/torch-pme, OpenMM, openmm/NNPOps, Huawei MindSPONGE, NVIDIA nvalchemi-toolkit-ops, TorchSim | OpenMM CUDA, NNPOps CUDA, MindSPONGE CUDA/Ascend, NVIDIA nvalchemiops |
| `M2-L1-01` | `pinn_activation_deriv_fused` | L1 | **7** | Tier-S 母算子支柱 | PINNs, SIREN, TorchPhysics, DeepXDE, MindFlow, NVIDIA PhysicsNeMo, PirateNet | NVIDIA PhysicsNeMo, MindFlow |
| `M2-L3-01` | `batched_laplacian_autodiff` | L3 | **8** | Tier-S 母算子支柱 | PINNs, TorchPhysics, SciKernelBench, DeepXDE, NVIDIA PhysicsNeMo, MindFlow, Deep Ritz, pytorch#91469 | SciKernelBench, NVIDIA PhysicsNeMo |
| `M2-L3-02` | `batched_jacobian_autodiff` | L3 | **6** | Tier-S 母算子支柱 | TorchPhysics, SciKernelBench, DeepXDE, NVIDIA PhysicsNeMo, MindFlow, pytorch#176077 | SciKernelBench |
| `M2-L3-03` | `vector_convection_divergence` | L3 | **5** | Tier-A 领域核心核 | TorchPhysics, SciKernelBench, MindFlow, DeepXDE, NVIDIA PhysicsNeMo | SciKernelBench, MindFlow |
| `M2-L3-04` | `symmetric_gradient_matrix_divergence` | L3 | **4** | Tier-A 领域核心核 | TorchPhysics, SciKernelBench, DeepXDE, NVIDIA PhysicsNeMo | SciKernelBench |
| `M2-L3-05` | `vector_curl_maxwell_residual` | L3 | **5** | Tier-A 领域核心核 | Huawei MindElec, TorchPhysics, SciKernelBench, NVIDIA PhysicsNeMo, MaxwellNet | MindElec, SciKernelBench |
| `M2-L3-06` | `mesh_cotangent_laplacian_gradient` | L3 | **5** | Tier-A 领域核心核 | NVIDIA PhysicsNeMo-Mesh, PyTorch3D, Kaolin, PyTorch Geometric, Discrete Differential Geometry | PyTorch3D CUDA, NVIDIA Kaolin CUDA |
| `M2-L3-07` | `time_dependent_burgers_heat_residual` | L3 | **6** | Tier-S 母算子支柱 | PINNs, TorchPhysics, SciKernelBench, DeepXDE, MindFlow, NVIDIA PhysicsNeMo | SciKernelBench, MindFlow |
| `M2-L3-08` | `fourier_feature_encoding_deriv` | L3 | **5** | Tier-A 领域核心核 | Fourier-Feature PINN, NVIDIA PhysicsNeMo, DeepXDE, SIREN/INR, MindFlow | NVIDIA PhysicsNeMo |
| `M2-L3-09` | `batched_spatial_gradient_jvp` | L3 | **6** | Tier-S 母算子支柱 | PINNs, TorchPhysics, SciKernelBench, DeepXDE, MindFlow, NVIDIA PhysicsNeMo | SciKernelBench, MindFlow |
| `M2-L3-10` | `normal_derivative_boundary` | L3 | **4** | Tier-A 领域核心核 | TorchPhysics, SciKernelBench, DeepXDE, NVIDIA PhysicsNeMo | SciKernelBench |
| `M2-L3-12` | `deeponet_branch_trunk_deriv` | L3 | **5** | Tier-S 母算子支柱 | DeepONet (Nature MI'21), DeepXDE, NVIDIA PhysicsNeMo, MindFlow, PI-DeepONet | DeepXDE, NVIDIA PhysicsNeMo |
| `M2-L3-13` | `kan_bspline_contraction` | L3 | **5** | Tier-S 母算子支柱 | pykan (ICLR'25), efficient-kan, PIKAN, NVIDIA PhysicsNeMo#494, fast-kan | Triton-KAN / fast-kan CUDA |
| `M2-L4-01` | `pinn_navier_stokes_residual` | L4 | **6** | Tier-S 母算子支柱 | PINNs, Huawei MindFlow, NVIDIA PhysicsNeMo, TorchPhysics, SciKernelBench, DeepXDE | SciKernelBench, MindFlow |
| `M2-L4-02` | `deep_ritz_contact_interface_residual` | L4 | **4** | Tier-A 领域核心核 | Deep Ritz, TorchPhysics, SciKernelBench, DeepXDE | SciKernelBench |
| `M2-L4-03` | `inverse_pinn_param_identification_step` | L4 | **5** | Tier-A 领域核心核 | Hidden Fluid Mechanics (Science'20), DeepXDE, TorchPhysics, SciKernelBench, MindFlow | SciKernelBench |
| `M2-L4-04` | `helmholtz_wave_pinn_residual` | L4 | **5** | Tier-A 领域核心核 | SIREN, TorchPhysics, SciKernelBench, MindElec, DeepXDE | SciKernelBench, MindElec |
| `M2-L4-05` | `multi_subdomain_xpinn_interface_residual` | L4 | **4** | Tier-A 领域核心核 | XPINN, TorchPhysics, SciKernelBench, DeepXDE | SciKernelBench |
| `M2-L5-01` | `forward_mode_laplacian_propagation` | L5 | **5** | Tier-A 领域核心核 | microsoft/folx (Nature MI'24), DeepMind FermiNet, LapNet, Psiformer, pytorch#176077 | microsoft/folx |
| `M2-L5-02` | `neural_ode_adjoint_rk4_step` | L5 | **4** | Tier-S 母算子支柱 | rtqichen/torchdiffeq (NeurIPS Best), Diffrax, TorchDyn, Continuous Normalizing Flows | torchdiffeq |
| `M2-L5-03` | `sde_milstein_diffusion_step` | L5 | **4** | Tier-S 母算子支柱 | google-research/torchsde (1.96M/mo), Diffrax, Score-SDE, Langevin/Brownian Physics | torchsde |
| `M3-L1-01` | `radial_bessel_cutoff_basis` | L1 | **7** | Tier-S 母算子支柱 | DimeNet, MACE, NequIP, Allegro, FAIRChem (EquiformerV2), TorchMD-Net, DeePMD | NVIDIA cuEquivariance, NNPOps CUDA |
| `M3-L2-01` | `spherical_harmonics_3d` | L2 | **8** | Tier-S 母算子支柱 | e3nn, NVIDIA cuEquivariance, Intel EquiTriton, OpenEquivariance, MACE, NequIP, FAIRChem, DiffDock | NVIDIA cuEquivariance CUDA, Intel EquiTriton, OpenEquivariance CUDA |
| `M3-L2-02` | `wigner_d_rotation` | L2 | **4** | Tier-S 母算子支柱 | e3nn, Meta FAIRChem (eSCN/EquiformerV2/UMA), NVIDIA cuEquivariance, DiffDock | NVIDIA cuEquivariance CUDA, FAIRChem |
| `M3-L3-02` | `irreps_layout_transpose_linear` | L3 | **5** | Tier-S 母算子支柱 | e3nn, NVIDIA cuEquivariance, MACE, NequIP, FAIRChem | NVIDIA cuEquivariance CUDA |
| `M3-L3-03` | `ani_aev_radial_angular_symmetry` | L3 | **5** | Tier-A 领域核心核 | aiqm/torchani (cuaev), openmm/NNPOps, ANI-1x/2x, OpenMM-Torch, MindSPONGE | TorchANI cuaev CUDA, OpenMM NNPOps CUDA |
| `M3-L3-04` | `egnn_equivariant_coord_update` | L3 | **5** | Tier-A 领域核心核 | vgsatorras/egnn (ICML'21), EDM (Equivariant Diffusion), GeoLDM, EquiBind, PyG | PyG / torch-scatter CUDA |
| `M3-L3-05` | `se3_so3_lie_group_exp_log` | L3 | **5** | Tier-A 领域核心核 | pypose/pypose, facebookresearch/theseus, RosettaCommons/RFdiffusion, FrameFlow, OpenFold/DiffDock | Theseus CUDA, PyPose |
| `M3-L4-01` | `cg_channelwise_tensor_product` | L4 | **8** | Tier-S 母算子支柱 | e3nn, NVIDIA cuEquivariance, OpenEquivariance, MACE, NequIP, Allegro, DiffDock, MindChemistry | NVIDIA cuEquivariance CUDA, OpenEquivariance CUDA, Symmetrix C++ |
| `M3-L4-02` | `cg_fully_connected_tp_conv` | L4 | **6** | Tier-S 母算子支柱 | e3nn, NVIDIA cuEquivariance, OpenEquivariance, NequIP, DiffDock, MACE | NVIDIA cuEquivariance CUDA, OpenEquivariance CUDA |
| `M3-L4-03` | `mace_symmetric_contraction` | L4 | **5** | Tier-S 母算子支柱 | ACEsuit/mace (MACE-MP-0), NVIDIA cuEquivariance, wcwitt/symmetrix, TorchSim, ACEsuit/mace#1474 | NVIDIA cuEquivariance CUDA, Symmetrix C++ |
| `M3-L4-04` | `so2_equivariant_conv` | L4 | **5** | Tier-S 母算子支柱 | Meta FAIRChem (eSCN), EquiformerV2, Meta UMA, NVIDIA cuEquivariance, FAIRChem#2305 | NVIDIA cuEquivariance CUDA, FAIRChem |
| `M3-L4-05` | `batched_mole_mixture_of_linear_experts` | L4 | **4** | Tier-S 母算子支柱 | Meta FAIRChem UMA (2025), FAIRChem#2305, TorchSim, Multi-domain MLIPs | FAIRChem (Issue #2305 Launch-Bound Gap) |
| `M3-L5-01` | `equivariant_mp_force_backward` | L5 | **6** | Tier-S 母算子支柱 | MACE, NequIP, Meta FAIRChem/UMA, Allegro, TorchSim, MindChemistry | NVIDIA cuEquivariance CUDA, OpenEquivariance CUDA, Symmetrix |
| `M4-L2-01` | `protein_k_nearest_edge_features` | L2 | **5** | Tier-S 母算子支柱 | ProteinMPNN (Science'22), ESM-IF, FrameDiff, VitaKernels, LigandMPNN | VitaKernels |
| `M4-L3-01` | `attention_with_pair_bias` | L3 | **6** | Tier-S 母算子支柱 | AlphaFold 3, Boltz-1/2, Protenix, Chai-1, NVIDIA cuEquivariance, VitaKernels | NVIDIA cuEquivariance CUDA, Boltz/Protenix Triton |
| `M4-L3-02` | `outer_product_mean` | L3 | **8** | Tier-S 母算子支柱 | AlphaFold 2, OpenFold, AlphaFold 3, Boltz-1/2, Protenix, FastFold, MindSPONGE, VitaKernels | OpenFold/FastFold CUDA, Boltz Triton |
| `M4-L3-03` | `msa_pair_weighted_averaging` | L3 | **5** | Tier-S 母算子支柱 | AlphaFold 3, Boltz-1/2, Protenix, Chai-1, VitaKernels | Protenix/Boltz Triton |
| `M4-L3-04` | `fape_rigid_frame_loss` | L3 | **5** | Tier-S 母算子支柱 | AlphaFold 2, OpenFold, ESMFold, Huawei MindSPONGE, FastFold | MindSPONGE, OpenFold |
| `M4-L3-05` | `transolver_physics_attention` | L3 | **4** | Tier-A 领域核心核 | thuml/Transolver (ICML'24), Transolver++, NVIDIA PhysicsNeMo (GeoTransolver), MindFlow | NVIDIA PhysicsNeMo |
| `M4-L3-06` | `hyena_short_long_gated_conv` | L3 | **5** | Tier-A 领域核心核 | HazyResearch Safari, HyenaDNA, Evo 2 (Nature'26), StripedHyena-2, VitaKernels | FlashFFTConv CUDA, StripedHyena Triton |
| `M4-L3-07` | `enformer_relpos_dna_attention` | L3 | **4** | Tier-A 领域核心核 | DeepMind Enformer (Nat. Meth.'21), enformer-pytorch, Borzoi, Genomics Regulatory LMs | FlashAttention-adapted Enformer |
| `M4-L4-01` | `triangle_multiplicative_update` | L4 | **10** | Tier-S 母算子支柱 | AlphaFold 2, OpenFold, AlphaFold 3, Boltz-1/2, Protenix, Chai-1, NVIDIA cuEquivariance, GPU MODE BioML, MindSPONGE, VitaKernels | NVIDIA cuEquivariance CUDA, GPU MODE TriMul Triton, Boltz/Protenix Triton |
| `M4-L4-02` | `triangle_self_attention` | L4 | **11** | Tier-S 母算子支柱 | AlphaFold 2, OpenFold, AlphaFold 3, Boltz-1/2, Protenix, Chai-1, Microsoft DeepSpeed4Science, NVIDIA cuEquivariance, FastFold, MindSPONGE, VitaKernels | DeepSpeed4Science CUDA, NVIDIA cuEquivariance CUDA, Protenix/Boltz Triton (#379) |
| `M4-L4-03` | `invariant_point_attention` | L4 | **8** | Tier-S 母算子支柱 | AlphaFold 2, OpenFold, RFdiffusion (Nature'23), FrameDiff, FrameFlow, FastFold, MindSPONGE, VitaKernels | FastFold CUDA, OpenFold, MindSPONGE |
| `M4-L4-04` | `atom_local_window_attention` | L4 | **5** | Tier-S 母算子支柱 | AlphaFold 3, Boltz-1/2, Protenix, Chai-1, VitaKernels | Boltz/Protenix Triton |
| `M4-L4-05` | `earth_3d_shifted_window_attention` | L4 | **4** | Tier-A 领域核心核 | Huawei Pangu-Weather (Nature'23), Microsoft Aurora (Nature'25), MindEarth, Swin3D Weather | MindEarth, Aurora |
| `M4-L4-06` | `bi_directional_ssm_scan_genomics` | L4 | **3** | Tier-A 领域核心核 | Caduceus (ICML'24), Mamba-DNA, Genomics Bi-SSM | Mamba SelectiveScan CUDA |
| `M4-L4-07` | `spherical_neighborhood_attention_s2` | L4 | **3** | Tier-A 领域核心核 | NVIDIA torch-harmonics (#377/#430), NVIDIA Makani, NVIDIA PhysicsNeMo | NVIDIA torch-harmonics CUDA |
| `M5-L1-01` | `lennard_jones_coulomb_pair_force` | L1 | **6** | Tier-S 母算子支柱 | OpenMM, Huawei MindSPONGE, JAX-MD, LAMMPS, TorchSim, Metal-Sci | OpenMM CUDA, MindSPONGE CUDA/Ascend, LAMMPS Kokkos |
| `M5-L1-02` | `md_velocity_verlet_fire_step` | L1 | **5** | Tier-A 领域核心核 | TorchSim (40.6k/mo), NVIDIA nvalchemi-toolkit-ops, OpenMM, Huawei MindSPONGE, JAX-MD | NVIDIA nvalchemiops Warp/CUDA, OpenMM CUDA |
| `M5-L2-01` | `bonded_angle_dihedral_force` | L2 | **4** | Tier-A 领域核心核 | Huawei MindSPONGE, OpenMM, TorchMD, AMBER/CHARMM MD | MindSPONGE CUDA/Ascend, OpenMM CUDA |
| `M5-L2-02` | `dft_d3_bj_dispersion_correction` | L2 | **6** | Tier-S 母算子支柱 | dftd3/tad-dftd3, NVIDIA nvalchemi-toolkit-ops, MACE-D3, TorchSim, FAIRChem, s-dftd3 | NVIDIA nvalchemiops CUDA, torch-dftd CuPy |
| `M5-L2-03` | `segmented_scatter_reduce` | L2 | **8** | Tier-S 母算子支柱 | PyTorch Geometric (24k★), torch-scatter, GraphCast, MACE, NequIP, MeshGraphNets, NVIDIA PhysicsNeMo, neuraloperator (GINO#733) | torch-scatter CUDA, PyG CUDA, NVIDIA nvalchemiops |
| `M5-L2-04` | `stencil_3d_high_order_fd` | L2 | **6** | Tier-S 母算子支柱 | Metal-Sci, Berkeley 13 Dwarfs, MindFlow, Devito, Deepwave, NVIDIA Warp | Devito C/CUDA, NVIDIA Warp, Metal-Sci |
| `M5-L2-05` | `scvi_zinb_likelihood_grad` | L2 | **5** | Tier-S 母算子支柱 | scvi-tools (52.8k/mo), scVI (Nat. Meth.'18), scANVI, totalVI, Pyro/Cell2Location | scvi-tools PyTorch |
| `M5-L3-02` | `fused_edge_graph_attention_sddmm_spmm` | L3 | **6** | Tier-S 母算子支柱 | DeepMind GraphCast (Science'23), MeshGraphNets (ICLR'21), ECMWF AIFS, PyTorch Geometric, DeepKernelBench, DGL/FusedGAT | DGL/PyG SDDMM+SpMM CUDA, cuGraph-ops CUDA |
| `M5-L3-03` | `lbm_d3q19_collision_streaming` | L3 | **5** | Tier-A 领域核心核 | NVIDIA Warp, Metal-Sci, MindFlow, Lettuce/XLB (Differentiable LBM), Palabos | NVIDIA Warp CUDA, XLB/Metal-Sci |
| `M5-L3-04` | `ewald_reciprocal_sum` | L3 | **5** | Tier-A 领域核心核 | lab-cosmo/torch-pme, CACE-LES (Nat. Comms'24), NVIDIA nvalchemi-toolkit-ops, OpenMM, MindSPONGE | NVIDIA nvalchemiops CUDA, OpenMM CUDA |
| `M5-L3-05` | `tridiagonal_batched_thomas_cr_solver` | L3 | **4** | Tier-A 领域核心核 | Berkeley 13 Dwarfs, NVIDIA cuSPARSE (gtsv), Implicit ADI Weather/CFD, Compact FD Solvers | NVIDIA cuSPARSE CUDA |
| `M5-L3-06` | `fdtd_scalar_pml_wave_step` | L3 | **4** | Tier-S 母算子支柱 | ar4/deepwave (30.8k/mo), Devito FWI, Seismic RTM/FWI, Ultrasound FWI | Deepwave CUDA/C (.cu/.c), Devito CUDA |
| `M5-L3-07` | `sinkhorn_log_domain_ot` | L3 | **5** | Tier-A 领域核心核 | jeanfeydy/geomloss (29.4k/mo), PyKeOps, OTT-JAX, POT, Single-Cell Trajectory OT | PyKeOps CUDA JIT, OTT-JAX |
| `M5-L3-08` | `grouped_conv3d_transpose3d_sci` | L3 | **4** | Tier-S 母算子支柱 | MIC-DKFZ/nnUNet (234k/mo, 15.2k cites), Project-MONAI (8.9k★), Ascend/pytorch#52,#85, 3D CFD/Weather U-Net | cuDNN 3D Conv, Ascend CANN (Gaps #52/#85) |
| `M5-L4-03` | `chunked_gno_integral_transform` | L4 | **4** | Tier-S 母算子支柱 | neuraloperator GINO/GNO (#726/#740/#337), NVIDIA PhysicsNeMo, PyG, Irregular CAD CFD | neuraloperator (Issue #726 Chunking Gap) |
