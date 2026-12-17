# `ascend-sci-kernel`（ASK）v2 分类总纲与华为 `CANN Bench` 合入路线图

> 本文档取代早期 v1 的“学科与数学混排分类”，确立 **「主分类 = 6 大计算数学范式」×「业务多标签 = 科学应用域 + 华为 MindScience」×「难度分级 = 华为 CANN Bench L1–L5」** 的正交体系。

---

## 1. 为什么从 v1 重构为 v2？

1. **消除交叉归类歧义**：同一个底层算子横跨多个学科（例如 FFT 同时服务流体 FNO、气象 SFNO、分子 PME、基因组 FlashFFTConv、冷冻电镜 NUFFT；PINN 同时服务流体、电磁、固体、热学）。按**计算数学/算子范式**建主目录，每个算子归属唯一；按**科学域与 MindScience 套件**打多标签，兼顾科研视角与业务检索。
2. **对齐华为官方 `CANN Bench` 与 `CANN` 算子库架构**：华为 CANN 底层以计算范式组织（如 `ops-fft`、`ops-math`），`CANN Bench Season 2` 按 L1–L5 组织 60 个通用算子（目前 AI4Sci 覆盖为 0）。v2 架构可直接作为 `CANN Bench` 的 **AI4Sci Track** 增量并入。
3. **形成 T 型核心竞争力**：聚焦两条纵深旗舰线——**M1（FFT 与谱变换，17 题）** 和 **M2（PINN / ODE / PDE 高阶微分，19 题）**——覆盖完整进阶梯队，同时通过 M3–M6（33 题）保持 AI4Sci 全生态广度。全部 69 道主基准算子均具备纯 PyTorch 上游参考实现，100% 兼容华为 `CANN Bench` 在线 `golden.py` 规范（10 道仅含 C/C++/CUDA 上游库的算子已移入库存表 [`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)，不列入主基准）。

---

## 2. 69 个主基准标准算子分布全景（`catalog/operators_v2.csv`）

### 2.1 数学范式 × CANN L1–L5 矩阵（严格对齐华为 `CANN Bench` 硬件计算单元口径）

> **L1–L5 硬件单元划分口径**（对齐华为 `CANN Bench` 技术报告 Table 2 与 Season 2）：
> * **L1（纯 Vector 单原语）**：仅使用 Vector Core 的基础逐元素/激活原语（严禁含矩阵乘 Cube）；
> * **L2（纯 Vector 复合）**：复杂复合 Vector Core 算子（归约、归一化、索引、片上蝶形、局部 Stencil），**严禁含矩阵乘 Cube**；
> * **L3（Cube + Vector / 复杂多维 Tiling）**：引入矩阵乘（Cube）与 Vector 结合，或复杂多维转置/排序重排；
> * **L4（Cube–Vector 深度融合流水线）**：单 Kernel 内紧密协同的长链路矩阵-向量融合计算流；
> * **L5（挑战级）**：突破静态规整流水线的**有状态递推 / 动态稀疏 / 多阶段强数据依赖 / 数据驱动控制流**算子。

| 主分类（`math_category`） | 角色 | L1 | L2 | L3 | L4 | L5 | 小计 | P0 | P1 | P2 |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`M1_Spectral_FFT`** | ★ 旗舰 1 | 0 | 3 | 8 | 4 | 2 | **17** | 10 | 7 | 0 |
| **`M2_Autodiff_PDE_PINN`** | ★ 旗舰 2 | 1 | 0 | 11 | 5 | 2 | **19** | 7 | 10 | 2 |
| **`M3_Equivariant_Tensor`** | 生态核心 | 1 | 2 | 1 | 4 | 1 | **9** | 6 | 3 | 0 |
| **`M4_HighDim_SciAttention`** | 生态核心 | 0 | 1 | 6 | 6 | 0 | **13** | 7 | 4 | 2 |
| **`M5_Mesh_Particle_Sparse`** | 生态核心 | 2 | 3 | 4 | 1 | 0 | **10** | 4 | 4 | 2 |
| **`M6_SciLinAlg_Quantum`** | 生态前沿 | 0 | 0 | 1 | 0 | 0 | **1** | 1 | 0 | 0 |
| **总计** | — | **4** | **9** | **31** | **20** | **5** | **69** | **35** | **28** | **6** |

> 对比华为 `CANN Bench Season 2`（`2 / 13 / 27 / 13 / 5 = 60`）：v2 严格保证 L1–L2（13 题）全部为纯 Vector Core 算子，L3–L4（51 题，占 73.9%）聚焦 Cube+Vector 混合与深度融合，L5 恰好同为 5 道硬核前沿挑战题；其中 64 题为昇腾原生精度主线（`Core_NPU_Native`），5 题为 FP64 拓展（暂缓）。

### 2.2 与现有 Benchmark 的查重边界
* **vs 华为 `CANN Bench Season 2`（60 题）**：排除全部通用 DL 算子（标准 `MatMul`、`Softmax`、`SwiGLU`、`Conv2D`、`Gather`、`TopK`、`SelectiveScan` 等）。注：Season 2 的 `level4/fft_conv` 已收录 Hyena 因果长卷积（纯 FP32 蝶形），本仓 `M1-L4-01 flash_fft_long_conv` 聚焦 **Bailey 矩阵分解上 Cube/Tensor Core 的超长序列卷积**（$64\text{K}\sim 4\text{M}$），在算法与硬件路径上与其形成互补。
* **vs `SciKernelBench`（ICML 2026 Workshop）**：不照搬其 84 个仅改维度的 L1 变体，在 `M2` 中完整保留其 8 类核心微分原语 + 强形式/变分/接触/反问题 L2 残差，并**重点超越之处**在于补齐了：① `pinn_activation_deriv_fused` / `fourier_feature_encoding_deriv` 现代 PINN 前端；② `vector_curl_maxwell_residual`（电磁 `MindElec`）；③ `stiff_ode_chemical_kinetics_residual`（刚性 ODE）；④ `forward_mode_laplacian_propagation`（高维 L5 前向拉普拉斯）；⑤ `neural_ode_adjoint_rk4_step`（伴随法）。
* **vs `VitaKernels`（arXiv:2612.22237）**：仅抽取跨模型复用度最高的 8 个生物大分子/基因组标杆母算子，剔除单模型小众变体，并补齐 Backward 评测。
* **vs `Metal-Sci` / `DeepKernelBench`**：吸收经典 Stencil / LBM / N-Body / Neighbor-List / FFT / FNO / AFNO / GNN 范式，统一升级为可微 PyTorch + CUDA/Ascend 跨平台标准规格。

---

## 3. 面向华为 `CANN Bench` 的分阶段合入路线图

建议优先从 **M1（FFT）** 与 **M2（PINN）** 两条旗舰线的 `P0` + `Batch1_NPU_Friendly` 算子切入，再逐步扩展到生态全集：

* **Phase 1（双旗舰 MVP 闭环，约 12 题）**：
  * M1 FFT 线（8 题）：`complex_spectral_trunc_mul`、`batched_fft_1d_small_shared`、`batched_fft_1d_mixed_radix`、`batched_rfft_irfft_2d_3d_mixed_radix`、`stockham_matrix_fft_tensorcore`、`dct_dst_fast_poisson_solver`、`fno_2d_spectral_conv`、`flash_fft_long_conv`（**直连 `CANN ops-fft` 与 `MindFlow`**）
  * M2 PINN 线（4 题）：`pinn_activation_deriv_fused`、`batched_spatial_gradient_jvp`、`vector_curl_maxwell_residual`、`pinn_navier_stokes_residual`（**直连 `MindFlow` 与 `MindElec`**）
* **Phase 2（双旗舰 L5 攻坚 + 生态高适配 P0，约 13 题）**：
  * 补齐 M1/M2 硬骨头：`real_spherical_harmonic_transform`、`pme_full_bspline_fft_force`、`batched_laplacian_autodiff`、`forward_mode_laplacian_propagation`
  * 补齐 M3–M5 昇腾高适配 P0：`triangle_multiplicative_update`、`triangle_self_attention`、`attention_with_pair_bias`、`outer_product_mean`、`invariant_point_attention`、`transolver_physics_attention`、`earth_3d_shifted_window_attention`、`radial_bessel_cutoff_basis`、`spherical_harmonics_3d`、`lennard_jones_coulomb_pair_force`、`stencil_3d_high_order_fd`
* **Phase 3（牵引 CANN 演进的稀疏/高阶 P0 挑战集，约 7 题）**：
  * `cg_channelwise_tensor_product`、`mace_symmetric_contraction`、`so2_equivariant_conv`、`equivariant_mp_force_backward`、`segmented_scatter_reduce`、`fused_edge_graph_attention_sddmm_spmm`（以及 FP64 拓展区的 `batched_slater_logdet_inverse`）
