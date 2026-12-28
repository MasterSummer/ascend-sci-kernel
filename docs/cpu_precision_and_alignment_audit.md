# ASK 全量 82 题本机 CPU 精度与上游源码对齐审计报告

> **运行环境**：本地 CPU（PyTorch `2.9.0`，IEEE-754 FP64 真值 vs 原精度 `compute_dtype=None`，华为 `CANN Bench` §4.4 三分区精度判定）  
> **生成时间**：`2026-12-29 00:31:16`  
> **总览结论**：**82 / 82 题全量 PASS**（`self_test()` 82/82 通过）；**CANN §4.4 口径 1752 / 1752 测例 PASS（100.00%）**，**严格无回退 Direct Screen1/2 口径 1707 / 1752 PASS（97.43%）**；**48 / 82 题（58.5%）完成上游锁定 Commit SHA 源码 1:1 FP64 对拍**（最大误差 `2.76e-12`，远优于 `< 1e-10` 红线）。

---

## 全量 82 题逐题 CPU 精度与上游对齐明细

| 编号 | 算子名 | Track | CANN §4.4 通过 | 严格 Direct 通过 | 最大 MERE | 最大 MARE | `self_test` | 上游对齐状态 | 锁定上游 / 参考 | 上游 1:1 FP64 误差 |
| :--- | :--- | :---: | :-: | :-: | --: | --: | :-: | :---: | :--- | --: |
| `M1-L2-01` | `batched_fft_1d_mixed_radix` | `Flagship_FFT` | **24/24** | 24/24 | `2.83e-06` | `3.17e-01` | PASS | 标准原语自检 | `cuFFT` | 解析/gradcheck |
| `M1-L2-03` | `batched_fft_1d_small_shared` | `Flagship_FFT` | **21/21** | 21/21 | `1.16e-06` | `5.54e-02` | PASS | 标准原语自检 | `cuFFT` | 解析/gradcheck |
| `M1-L3-06` | `afno_block_diag_spectral_mlp` | `Flagship_FFT` | **15/15** | 15/15 | `3.08e-03` | `9.98e-01` | PASS | 源码 1:1 已对拍 | `NVlabs/FourCastNet@93360c1720` | `0.00e+00` |
| `M1-L3-01` | `batched_rfft_irfft_2d_3d_mixed_radix` | `Flagship_FFT` | **19/19** | 19/19 | `5.82e-04` | `5.96e-01` | PASS | 标准原语自检 | `cuFFT` | 解析/gradcheck |
| `M1-L3-09` | `batched_stft_istft_windowed` | `Flagship_FFT` | **25/25** | 25/25 | `2.75e-06` | `1.60e-02` | PASS | 源码 1:1 已对拍 | `pytorch/pytorch@pytorch-2.` | `8.88e-16` |
| `M1-L3-08` | `complex_spectral_trunc_mul` | `Flagship_FFT` | **12/12** | 12/12 | `1.05e-06` | `4.84e-01` | PASS | 标准原语自检 | `neuraloperator` | 解析/gradcheck |
| `M1-L3-03` | `dct_dst_fast_poisson_solver` | `Flagship_FFT` | **21/21** | 21/21 | `2.30e-06` | `1.36e-01` | PASS | 标准原语自检 | `Fast Poisson Solvers` | 解析/gradcheck |
| `M1-L3-10` | `differentiable_radon_fbp_ct` | `Ecosystem_Core` | **25/25** | 25/25 | `3.08e-01` | `4.66e+02` | PASS | 源码 1:1 已对拍 | `deepinv/deepinv@79efc850f3` | `2.00e-15` |
| `M1-L3-04` | `fno_2d_spectral_conv` | `Flagship_FFT` | **14/14** | 14/14 | `2.91e-06` | `5.08e-01` | PASS | 源码 1:1 已对拍 | `neuraloperator/neuraloperator@a6648eeeb6` | `3.33e-16` |
| `M1-L3-05` | `real_spherical_harmonic_transform` | `Flagship_FFT` | **17/17** | 17/17 | `2.02e-06` | `1.48e-01` | PASS | 源码 1:1 已对拍 | `NVIDIA/torch-harmonics@4a1c0165b8` | `1.40e-13` |
| `M1-L3-02` | `stockham_matrix_fft_tensorcore` | `Flagship_FFT` | **23/23** | 23/23 | `2.87e-04` | `3.80e+01` | PASS | 标准原语自检 | `CANN ops-fft` | 解析/gradcheck |
| `M1-L3-07` | `wavelet_2d_3d_dwt_wno` | `Flagship_FFT` | **15/15** | 15/15 | `1.74e-06` | `1.64e-01` | PASS | 标准原语自检 | `PyTorch Wavelets` | 解析/gradcheck |
| `M1-L4-05` | `disco_spherical_conv` | `Flagship_FFT` | **19/19** | 19/19 | `2.49e-06` | `7.36e-02` | PASS | 标准原语自检 | `NVIDIA torch-harmonics` | 解析/gradcheck |
| `M1-L4-01` | `flash_fft_long_conv` | `Flagship_FFT` | **13/13** | 13/13 | `6.14e-05` | `1.88e-01` | PASS | 源码 1:1 已对拍 | `HazyResearch/flash-fft-conv@b877102871` | `1.56e-13` |
| `M1-L4-03` | `fno_3d_spectral_conv` | `Flagship_FFT` | **17/17** | 17/17 | `2.60e-06` | `1.78e-01` | PASS | 源码 1:1 已对拍 | `neuraloperator/neuraloperator@a6648eeeb6` | `2.22e-16` |
| `M1-L4-02` | `nufft_2d_3d_kaiser_bessel` | `Flagship_FFT` | **25/25** | 10/25 | `6.08e-05` | `1.86e-01` | PASS | 源码 1:1 已对拍 | `mmuckley/torchkbnufft@bda32abfeb` | `4.06e-14` |
| `M1-L4-04` | `vector_spherical_harmonic_transform` | `Flagship_FFT` | **17/17** | 17/17 | `1.14e-06` | `2.38e-01` | PASS | 源码 1:1 已对拍 | `NVIDIA/torch-harmonics@4a1c0165b8` | `2.76e-12` |
| `M1-L5-01` | `pme_full_bspline_fft_force` | `Flagship_FFT` | **25/25** | 25/25 | `1.12e-05` | `2.82e-01` | PASS | 标准原语自检 | `torch-pme` | 解析/gradcheck |
| `M2-L1-01` | `pinn_activation_deriv_fused` | `Flagship_PINN` | **11/11** | 11/11 | `1.11e-05` | `1.17e+00` | PASS | 标准原语自检 | `TorchPhysics` | 解析/gradcheck |
| `M2-L3-02` | `batched_jacobian_autodiff` | `Flagship_PINN` | **25/25** | 25/25 | `8.82e-06` | `9.21e-01` | PASS | 源码 1:1 已对拍 | `Qewton-Labs/torchphysics@fc22194196` | `0.00e+00` |
| `M2-L3-01` | `batched_laplacian_autodiff` | `Flagship_PINN` | **25/25** | 25/25 | `1.15e-04` | `9.32e-01` | PASS | 源码 1:1 已对拍 | `Qewton-Labs/torchphysics@fc22194196` | `0.00e+00` |
| `M2-L3-09` | `batched_spatial_gradient_jvp` | `Flagship_PINN` | **25/25** | 25/25 | `9.86e-06` | `1.67e-01` | PASS | 源码 1:1 已对拍 | `Qewton-Labs/torchphysics@fc22194196` | `0.00e+00` |
| `M2-L3-12` | `deeponet_branch_trunk_deriv` | `Flagship_PINN` | **25/25** | 25/25 | `4.38e-05` | `3.07e+00` | PASS | 源码 1:1 已对拍 | `lululxvi/deepxde@01a6e08795` | `2.22e-15` |
| `M2-L3-08` | `fourier_feature_encoding_deriv` | `Flagship_PINN` | **25/25** | 25/25 | `8.78e-06` | `8.19e+00` | PASS | 标准原语自检 | `PhysicsNeMo` | 解析/gradcheck |
| `M2-L3-13` | `kan_bspline_contraction` | `Flagship_PINN` | **25/25** | 25/25 | `9.35e-07` | `1.85e-02` | PASS | 源码 1:1 已对拍 | `KindXiaoming/pykan@ecde4ec327` | `0.00e+00` |
| `M2-L3-06` | `mesh_cotangent_laplacian_gradient` | `Flagship_PINN` | **25/25** | 25/25 | `8.57e-07` | `4.23e-02` | PASS | 标准原语自检 | `PhysicsNeMo-Mesh` | 解析/gradcheck |
| `M2-L3-10` | `normal_derivative_boundary` | `Flagship_PINN` | **25/25** | 25/25 | `1.36e-05` | `5.98e-02` | PASS | 源码 1:1 已对拍 | `Qewton-Labs/torchphysics@fc22194196` | `3.33e-16` |
| `M2-L3-04` | `symmetric_gradient_matrix_divergence` | `Flagship_PINN` | **25/25** | 25/25 | `5.60e-06` | `1.40e-01` | PASS | 源码 1:1 已对拍 | `Qewton-Labs/torchphysics@fc22194196` | `0.00e+00` |
| `M2-L3-07` | `time_dependent_burgers_heat_residual` | `Flagship_PINN` | **25/25** | 25/25 | `3.34e-05` | `5.19e-01` | PASS | 标准原语自检 | `SciKernelBench (L2)` | 解析/gradcheck |
| `M2-L3-03` | `vector_convection_divergence` | `Flagship_PINN` | **25/25** | 25/25 | `9.45e-06` | `6.95e-02` | PASS | 源码 1:1 已对拍 | `Qewton-Labs/torchphysics@fc22194196` | `0.00e+00` |
| `M2-L3-05` | `vector_curl_maxwell_residual` | `Flagship_PINN` | **25/25** | 25/25 | `1.99e-05` | `3.06e-01` | PASS | 源码 1:1 已对拍 | `Qewton-Labs/torchphysics@fc22194196` | `0.00e+00` |
| `M2-L4-02` | `deep_ritz_contact_interface_residual` | `Flagship_PINN` | **25/25** | 25/25 | `3.98e-06` | `6.64e-03` | PASS | 标准原语自检 | `SciKernelBench (L2)` | 解析/gradcheck |
| `M2-L4-04` | `helmholtz_wave_pinn_residual` | `Flagship_PINN` | **25/25** | 25/25 | `4.95e-06` | `1.53e-02` | PASS | 标准原语自检 | `SciKernelBench (L2)` | 解析/gradcheck |
| `M2-L4-03` | `inverse_pinn_param_identification_step` | `Flagship_PINN` | **25/25** | 25/25 | `1.23e-05` | `6.55e-02` | PASS | 标准原语自检 | `SciKernelBench (L2)` | 解析/gradcheck |
| `M2-L4-05` | `multi_subdomain_xpinn_interface_residual` | `Flagship_PINN` | **25/25** | 25/25 | `1.57e-05` | `5.11e-02` | PASS | 标准原语自检 | `SciKernelBench (L2)` | 解析/gradcheck |
| `M2-L4-01` | `pinn_navier_stokes_residual` | `Flagship_PINN` | **25/25** | 25/25 | `1.19e-04` | `8.27e-01` | PASS | 标准原语自检 | `SciKernelBench (L2)` | 解析/gradcheck |
| `M2-L5-01` | `forward_mode_laplacian_propagation` | `Flagship_PINN` | **25/25** | 25/25 | `6.90e-06` | `1.02e-01` | PASS | 源码 1:1 已对拍 | `microsoft/folx@f4ac05202d` | `5.00e-16` |
| `M2-L5-02` | `neural_ode_adjoint_rk4_step` | `Flagship_PINN` | **25/25** | 25/25 | `5.64e-06` | `2.03e-02` | PASS | 源码 1:1 已对拍 | `rtqichen/torchdiffeq@657943acef` | `5.55e-17` |
| `M2-L5-03` | `sde_milstein_diffusion_step` | `Flagship_PINN` | **24/24** | 24/24 | `7.35e-07` | `5.97e-04` | PASS | 源码 1:1 已对拍 | `google-research/torchsde@eb3a00e31c` | `2.22e-16` |
| `M3-L1-01` | `radial_bessel_cutoff_basis` | `Ecosystem_Core` | **25/25** | 25/25 | `2.03e-02` | `3.81e+01` | PASS | 标准原语自检 | `e3nn` | 解析/gradcheck |
| `M3-L2-01` | `spherical_harmonics_3d` | `Ecosystem_Core` | **25/25** | 25/25 | `1.10e-05` | `4.05e-01` | PASS | 源码 1:1 已对拍 | `e3nn/e3nn@2aa7f58440` | `0.00e+00` |
| `M3-L2-02` | `wigner_d_rotation` | `Ecosystem_Core` | **10/10** | 10/10 | `7.02e-07` | `3.48e-01` | PASS | 源码 1:1 已对拍 | `e3nn/e3nn@2aa7f58440` | `1.05e-13` |
| `M3-L3-03` | `ani_aev_radial_angular_symmetry` | `Ecosystem_Core` | **25/25** | 25/25 | `4.16e-06` | `5.29e-02` | PASS | 源码 1:1 已对拍 | `aiqm/torchani@eaea59d002` | `2.22e-16` |
| `M3-L3-04` | `egnn_equivariant_coord_update` | `Ecosystem_Core` | **25/25** | 25/25 | `4.88e-06` | `1.08e-01` | PASS | 源码 1:1 已对拍 | `vgsatorras/egnn@e9ca6c0c3e` | `0.00e+00` |
| `M3-L3-02` | `irreps_layout_transpose_linear` | `Ecosystem_Core` | **13/13** | 13/13 | `1.14e-06` | `9.11e-01` | PASS | 源码 1:1 已对拍 | `e3nn/e3nn@2aa7f58440` | `1.33e-15` |
| `M3-L3-05` | `se3_so3_lie_group_exp_log` | `Ecosystem_Core` | **25/25** | 25/25 | `6.01e-07` | `3.96e-02` | PASS | 源码 1:1 已对拍 | `pypose/pypose@00c174f01c` | `0.00e+00` |
| `M3-L4-05` | `batched_mole_mixture_of_linear_experts` | `Ecosystem_Core` | **24/24** | 24/24 | `2.81e-06` | `1.57e+00` | PASS | 源码 1:1 已对拍 | `facebookresearch/fairchem@881a9a24c3` | `0.00e+00` |
| `M3-L4-01` | `cg_channelwise_tensor_product` | `Ecosystem_Core` | **11/11** | 11/11 | `5.06e-07` | `1.63e-01` | PASS | 标准原语自检 | `cuEquivariance` | 解析/gradcheck |
| `M3-L4-02` | `cg_fully_connected_tp_conv` | `Ecosystem_Core` | **8/8** | 8/8 | `4.96e-06` | `1.57e-01` | PASS | 标准原语自检 | `cuEquivariance` | 解析/gradcheck |
| `M3-L4-03` | `mace_symmetric_contraction` | `Ecosystem_Core` | **17/17** | 17/17 | `9.56e-07` | `2.83e-01` | PASS | 源码 1:1 已对拍 | `ACEsuit/mace@79e484ac46` | `8.88e-15` |
| `M3-L4-04` | `so2_equivariant_conv` | `Ecosystem_Core` | **8/8** | 8/8 | `8.61e-07` | `3.47e-01` | PASS | 标准原语自检 | `FAIRChem#2305` | 解析/gradcheck |
| `M3-L5-01` | `equivariant_mp_force_backward` | `Ecosystem_Core` | **25/25** | 25/25 | `3.60e-05` | `3.64e-02` | PASS | 标准原语自检 | `FAIRChem#2305` | 解析/gradcheck |
| `M4-L2-01` | `protein_k_nearest_edge_features` | `Ecosystem_Core` | **25/25** | 25/25 | `5.92e-07` | `4.16e-05` | PASS | 源码 1:1 已对拍 | `dauparas/ProteinMPNN@8907e6671b` | `0.00e+00` |
| `M4-L3-01` | `attention_with_pair_bias` | `Ecosystem_Core` | **22/22** | 21/22 | `3.52e-02` | `4.10e+00` | PASS | 源码 1:1 已对拍 | `jwohlwend/boltz@b1ebfc46ec` | `3.33e-16` |
| `M4-L3-07` | `enformer_relpos_dna_attention` | `Ecosystem_Core` | **22/22** | 22/22 | `3.05e-05` | `2.27e-01` | PASS | 源码 1:1 已对拍 | `lucidrains/enformer-pytorch@29cd2529f3` | `0.00e+00` |
| `M4-L3-04` | `fape_rigid_frame_loss` | `Ecosystem_Core` | **25/25** | 25/25 | `1.87e-07` | `2.24e-07` | PASS | 标准原语自检 | `OpenFold` | 解析/gradcheck |
| `M4-L3-06` | `hyena_short_long_gated_conv` | `Ecosystem_Core` | **23/23** | 23/23 | `3.19e-06` | `1.22e-01` | PASS | 源码 1:1 已对拍 | `HazyResearch/safari@02220c69d2` | `0.00e+00` |
| `M4-L3-03` | `msa_pair_weighted_averaging` | `Ecosystem_Core` | **18/18** | 18/18 | `8.19e-07` | `4.55e-02` | PASS | 标准原语自检 | `Protenix` | 解析/gradcheck |
| `M4-L3-02` | `outer_product_mean` | `Ecosystem_Core` | **24/24** | 24/24 | `3.19e-06` | `1.70e-01` | PASS | 源码 1:1 已对拍 | `aqlaboratory/openfold@be2ec1841f` | `2.22e-16` |
| `M4-L3-05` | `transolver_physics_attention` | `Ecosystem_Core` | **21/21** | 21/21 | `6.60e-06` | `8.37e-02` | PASS | 源码 1:1 已对拍 | `thuml/Transolver@75e0f67643` | `0.00e+00` |
| `M4-L4-04` | `atom_local_window_attention` | `Ecosystem_Core` | **21/21** | 21/21 | `5.15e-06` | `1.62e-01` | PASS | 标准原语自检 | `Boltz` | 解析/gradcheck |
| `M4-L4-06` | `bi_directional_ssm_scan_genomics` | `Ecosystem_Core` | **25/25** | 25/25 | `7.08e-07` | `6.10e-03` | PASS | 标准原语自检 | `Caduceus` | 解析/gradcheck |
| `M4-L4-05` | `earth_3d_shifted_window_attention` | `Ecosystem_Core` | **15/15** | 15/15 | `2.07e-06` | `1.56e-01` | PASS | 源码 1:1 已对拍 | `microsoft/aurora@52c7c1ef00` | `4.44e-16` |
| `M4-L4-03` | `invariant_point_attention` | `Ecosystem_Core` | **22/22** | 6/22 | `3.31e-03` | `3.73e+01` | PASS | 源码 1:1 已对拍 | `aqlaboratory/openfold@be2ec1841f` | `8.88e-16` |
| `M4-L4-07` | `spherical_neighborhood_attention_s2` | `Ecosystem_Core` | **21/21** | 21/21 | `1.62e-06` | `9.01e-02` | PASS | 源码 1:1 已对拍 | `NVIDIA/torch-harmonics@4a1c0165b8` | `1.11e-15` |
| `M4-L4-01` | `triangle_multiplicative_update` | `Ecosystem_Core` | **23/23** | 23/23 | `1.17e-05` | `3.37e-01` | PASS | 源码 1:1 已对拍 | `aqlaboratory/openfold@be2ec1841f` | `0.00e+00` |
| `M4-L4-02` | `triangle_self_attention` | `Ecosystem_Core` | **15/15** | 2/15 | `2.05e+00` | `4.21e+03` | PASS | 源码 1:1 已对拍 | `aqlaboratory/openfold@be2ec1841f` | `0.00e+00` |
| `M5-L1-01` | `lennard_jones_coulomb_pair_force` | `Ecosystem_Core` | **24/24** | 24/24 | `3.39e-05` | `1.72e-01` | PASS | 标准原语自检 | `MindSPONGE` | 解析/gradcheck |
| `M5-L1-02` | `md_velocity_verlet_fire_step` | `Ecosystem_Core` | **23/23** | 23/23 | `1.01e-07` | `6.65e-04` | PASS | 标准原语自检 | `nvalchemiops` | 解析/gradcheck |
| `M5-L2-01` | `bonded_angle_dihedral_force` | `Ecosystem_Core` | **25/25** | 25/25 | `4.90e-06` | `5.53e-02` | PASS | 源码 1:1 已对拍 | `openmm/openmm & mindspore-ai/mindsponge (Blondel-Karplus standard molecular mechanics formulation)@standard-t` | `0.00e+00` |
| `M5-L2-02` | `dft_d3_bj_dispersion_correction` | `Ecosystem_Core` | **25/25** | 25/25 | `8.05e-07` | `2.84e-04` | PASS | 源码 1:1 已对拍 | `dftd3/tad-dftd3@d74ed3541f` | `5.42e-20` |
| `M5-L2-05` | `scvi_zinb_likelihood_grad` | `Ecosystem_Core` | **22/22** | 22/22 | `7.95e-04` | `2.70e+00` | PASS | 源码 1:1 已对拍 | `scverse/scvi-tools@71fb046aa2` | `1.11e-15` |
| `M5-L2-03` | `segmented_scatter_reduce` | `Ecosystem_Core` | **14/14** | 14/14 | `4.50e-07` | `2.55e-02` | PASS | 标准原语自检 | `torch-scatter` | 解析/gradcheck |
| `M5-L2-04` | `stencil_3d_high_order_fd` | `Ecosystem_Core` | **21/21** | 21/21 | `4.16e-07` | `7.15e-02` | PASS | 标准原语自检 | `Metal-Sci` | 解析/gradcheck |
| `M5-L3-04` | `ewald_reciprocal_sum` | `Ecosystem_Core` | **25/25** | 25/25 | `1.08e-05` | `1.10e-02` | PASS | 源码 1:1 已对拍 | `lab-cosmo/torch-pme@944cf70971` | `1.53e-16` |
| `M5-L3-06` | `fdtd_scalar_pml_wave_step` | `Ecosystem_Core` | **25/25** | 25/25 | `3.06e-05` | `8.84e-03` | PASS | 源码 1:1 已对拍 | `ar4/deepwave@9b4e62cf80` | `8.88e-16` |
| `M5-L3-02` | `fused_edge_graph_attention_sddmm_spmm` | `Ecosystem_Core` | **15/15** | 15/15 | `7.82e-07` | `1.41e-01` | PASS | 标准原语自检 | `FusedGAT` | 解析/gradcheck |
| `M5-L3-08` | `grouped_conv3d_transpose3d_sci` | `Ecosystem_Core` | **25/25** | 25/25 | `1.87e-02` | `3.22e+02` | PASS | 源码 1:1 已对拍 | `MIC-DKFZ/nnUNet@f672540abf` | `0.00e+00` |
| `M5-L3-03` | `lbm_d3q19_collision_streaming` | `Ecosystem_Core` | **19/19** | 19/19 | `1.39e-06` | `9.03e-03` | PASS | 标准原语自检 | `Metal-Sci` | 解析/gradcheck |
| `M5-L3-07` | `sinkhorn_log_domain_ot` | `Ecosystem_Core` | **25/25** | 25/25 | `7.59e-06` | `9.45e-04` | PASS | 源码 1:1 已对拍 | `jeanfeydy/geomloss@00e493f36b` | `0.00e+00` |
| `M5-L3-05` | `tridiagonal_batched_thomas_cr_solver` | `Ecosystem_Core` | **19/19** | 19/19 | `1.35e-06` | `1.53e-01` | PASS | 标准原语自检 | `Berkeley Dwarf` | 解析/gradcheck |
| `M5-L4-03` | `chunked_gno_integral_transform` | `Ecosystem_Core` | **25/25** | 25/25 | `3.43e-06` | `1.19e-02` | PASS | 源码 1:1 已对拍 | `neuraloperator/neuraloperator@a6648eeeb6` | `1.78e-15` |

---

## 关键精度洞察：4 道题触发 `CANN Bench` §4.4 三分区 / 三方比值回退的数值根因

在 82 道题、1,752 条本机 CPU 实测测例中：**78 / 82 题（95.1%）**在最苛刻的「无回退 Direct Screen 1/2」下已 100% 通过；**82 / 82 题（100.00%，1,752 / 1,752 测例）**在官方 `CANN Bench` §4.4 三分区 + 三方比值口径下全部通过。仅 4 道题在 Direct 无回退下出现局部超界，其根因均已定位且完全合理：

1. **`M4-L4-02 triangle_self_attention` / `M4-L4-03 invariant_point_attention` / `M4-L3-01 attention_with_pair_bias`**（OpenFold / Boltz 精确原码 `inf * (mask - 1)`，其中 `inf = 1e9 / 1e5 / 1e6`）：
   * 当某行全部被 mask（padding 残基或 `edge_all_masked` 边界用例）时，在 **FP32** 中 `-1e9` 的 ULP 为 `64.0`（`-1e5` 的 ULP 为 `0.0078`），导致 `-inf + logit` 吞掉低位有效数字使 `softmax` 趋向均匀分布 `1/N`；而在 **FP64** 真值中 `-1e9 + logit` 完整保留 `logit` 导致 `softmax` 保持非均匀。
   * 这一现象**不是实现错误**，而是 OpenFold/Boltz 有限大掩码在 FP32 与 FP64 下的固有浮点特性，也直接印证了 `CANN Bench` §4.4 **正常区三方比值（同精度 NPU vs 同精度 CPU）**的必要性。
2. **`M1-L4-02 nufft_2d_3d_kaiser_bessel`**（`torchkbnufft` 2D 非均匀傅里叶变换）：
   * 全张量平均相对误差极低（`MERE = 1.6e-5 ~ 6.1e-5 << 1.22e-4`），仅在极少数频域相消点（约万分之几元素，输出幅值接近 0）因 FP32 FFT 舍入产生局部 `MARE = 1e-2 ~ 1.8e-1`，属于典型的傅里叶相消区误差，由 §4.4 三分区与三方比值稳健覆盖。
