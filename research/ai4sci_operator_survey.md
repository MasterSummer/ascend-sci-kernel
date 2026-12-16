# AI4Sci KernelBench 算子广度调研、热点分析与查重遴选报告（v1.0）

> **调研目标**：构建面向 **AI for Science (AI4Sci)** 的高质量 GPU/NPU Kernel 候选算子池——兼顾**广度**（定制算子库 + 已有科学 Benchmark + 经典计算范式）与**精度**（顶流开源模型真实热点 + GitHub Issues/编译瓶颈），完成**去重归并**，并提前对齐 **华为官方 `CANN Bench`（L1–L5 难度体系与 Spec/Golden 范式）** 及 **MindScience** 行业场景。

---

## 1. 调研来源全景（广度 × 精度）

### 1.1 广度来源 A：工业界与开源定制算子库（18 个核心仓库）
> **筛选信号**：只有高频使用且性能痛点极强的算子，大厂与社区才会投入数月手写 CUDA / Triton / AscendC 内核。

| 生态阵营 | 核心库 | 覆盖科学领域 | 关键自定义 Kernel 家族 |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA-X / AI4Sci** | `cuEquivariance` | 化学/材料/生物结构 | `SegmentedPolynomial`、`ChannelWiseTensorProduct`、`SymmetricContraction`、`SphericalHarmonics`、`triangle_multiplicative_update`、`triangle_attention`、`attention_pair_bias` |
| **NVIDIA CUDA-X / AI4Sci** | `torch-harmonics` | 气象/气候/球面 PDE | `RealSHT`/`InverseRealSHT`、`RealVectorSHT`、`DiscreteContinuousConvS2 (DISCO)`、`SpectralConvS2`、`NeighborhoodAttentionS2` |
| **NVIDIA CUDA-X / AI4Sci** | `PhysicsNeMo` (`PhysicsNeMo-Mesh`) | 物理仿真/非结构化网格 | GPU Ragged `Adjacency`、BVH 空间查询、重心插值、网格离散微积分（余切拉普拉斯/散度/梯度） |
| **NVIDIA CUDA-X / AI4Sci** | `nvalchemiops` (ALCHEMI) | 分子模拟/材料计算 | Batched Neighbor List、解析 `DFT-D3(BJ)` 色散校正（能量+力+应力）、FIRE / Velocity Verlet |
| **NVIDIA CUDA-X / AI4Sci** | `NVIDIA Warp` / `cuQuantum` | 可微物理 / 量子计算 | MPM P2G/G2P、SPH/LBM、Sparse Solver、多比特门融合（`cuStateVec`）、张量网络超缩并（`cuTensorNet`） |
| **华为昇腾生态** | `MindScience` (`MindSPONGE` / `MindFlow` / `MindEarth` / `MindChemistry` / `MindElec`) + `CANN ops-fft` | 生物/MD、流体、气象、材料、电磁 | `NeighborList`、`PME`、Bond/Angle/Dihedral 力场、Stockham 矩阵化 `FFT/RFFT`、PINN/Maxwell 残差融合、球面/3D 气象大网格算子、图 Gather/Scatter 与等变基函数 |
| **开源几何与分子库** | `OpenEquivariance` / `EquiTriton` / `e3nn` / `DeePMD-kit` / `vesin` / `torch-pme` | MLIP / 分子动力学 | 稀疏 CG 张量积 JIT 核、Triton 球谐/等变核、DeePMD 查表压缩核、$O(N)$ PBC Cell-List、可微 Ewald / PME / P3M |
| **开源生物结构与基因组** | `DeepSpeed4Science` / `OpenFold` / `FastFold` / `FlashFFTConv` | 蛋白折叠 / 基因组 | `DS4Sci_EvoformerAttention`、`IPA`、`TriMul`、`OuterProductMean`、Tensor-Core 矩阵分解超长 FFT 卷积 |
| **开源量子、谱变换与图计算** | `gpu4pyscf` / `folx` / `cufinufft` / `torchkbnufft` / `torch-scatter` / `torch-sparse` / `torch-cluster` | 量子化学 / 成像谱方法 / GNN | 4 中心 ERI 积分、DFT Multigrid/XC 网格缩并、Forward Laplacian、非均匀 FFT (NUFFT)、CSR SpMM/SDDMM、Segmented Reduction、`radius_graph` |

### 1.2 广度来源 B：已有科学/硬件 Benchmark 边界审计（用于查重与补全）

| Benchmark | 规模与定位 | 覆盖范围 | 与本项目的查重/互补策略 |
| :--- | :--- | :--- | :--- |
| **华为 CANN Bench (Season 2)** | 60 算子（L1–L5: 2/13/27/13/5） | **纯通用 DL/LLM/CV**（`Exp`, `SwiGLU`, `Gather`, `Softmax`, `Conv2D`, `Matmul`, `TopK`, `LSTM`, `SelectiveScan`, `KimiDeltaAttention` 等） | **严格去重边界**：上述通用算子一律不收；**AI4Sci 在 CANN Bench 中目前为 0 覆盖**，是核心增量蓝海。 |
| **SciKernelBench** *(AI4Physics@ICML 2026)* | 144 任务（L1 84 微分原语 + L2 60 残差） | 仅覆盖 **TorchPhysics / PINN 高阶微分**（含 Gradient/Jacobian/Laplacian/Divergence/Matrix Div/Symmetric Grad/Normal Deriv/Convection，以及 Deep Ritz/Contact/Interface/Inverse/Flow） | **完整抽象映射（8 类原语 + 典型 L2 残差）**：剔除仅改维度/尺寸的 84 题重复膨胀，保留全部核心微分原语类型与变分/接触/流场残差，并补齐 3D 电磁旋度（`MindElec`）与 Forward Laplacian。 |
| **VitaKernels** *(arXiv:2612.22237)* | 108 任务（36 原子 + 72 模块） | 仅覆盖 **生命科学 AI 推理** | **只收跨模型母算子**：保留 AF2/3/Boltz/OpenFold/Evo2 高复用瓶颈算子，排除单模型小众变体，并补齐 Backward 评测。 |
| **DeepKernelBench** *(ORNL)* | 4 大类超算科学 AI | Attention, GEMM, GNN (GCN/SAGE/GIN), FNO/AFNO | 排除通用 Attention/GEMM，吸收 FNO/AFNO 与图消息传递。 |
| **Metal-Sci** *(ICML DL4Code)* | 10–12 任务 / 6 范式（Apple Metal） | Stencil, N-Body, LBM, Neighbor-List MD, Multi-Kernel PDE, FFT | 吸收其 6 类经典科学计算范式，并升级为支持 PyTorch/可微反向的 CUDA/NPU 版本。 |
| **GPU MODE BioML** | 社区标杆赛题 | AlphaFold3 `TriMul`（A100/H100/B200/MI300） | 直接纳入 P0 核心算子，作为跨硬件优化能力锚点。 |

### 1.3 精度来源：顶流开源模型热点与真实 GitHub Issues 证据

| 问题域 | 代表仓库 / 真实 Issue 证据 | 暴露的核心算子痛点 |
| :--- | :--- | :--- |
| **PyTorch 高阶导编译断层** | `pytorch/pytorch#91469`（AOTAutograd 不支持 double backward）、`#176077`（`vmap`+`compile`+`jvp` 失败）、`#204825`（自定义 `autograd.Function` 二阶导静默丢项） | PINNs 拉普拉斯、分子力场保守力训练（`create_graph=True`）无法靠 `torch.compile` 自动加速，**必须手写/生成自定义融合 Kernel**。 |
| **生物大分子显存墙与边界 Bug** | `bytedance/Protenix#379`（TriAttention Triton 核在非对齐长度 `S` 下出现 NaN 梯度与 mask 哨兵错误）；`jwohlwend/boltz`（>2000 残基 OOM、Triton 版本强锁导致 `TriMul` 加载失败）；`chai-1`（2048 token 硬上限）；`openfold`（`OuterProductMean` 与模板栈爆显存） | `TriMul`、`TriangleAttention`、`OuterProductMean`、`AtomWindowAttention`、`IPA` 极度依赖 SRAM Tiling 融合与严格的边界/mask 正确性验证。 |
| **等变 MLIP 规模化瓶颈** | `facebookresearch/fairchem#2305`（UMA 批量推理严重 Launch-bound，7,000 原子 MD 在 178GB 显存上 OOM）；`mir-group/nequip#621`（非周期邻域搜索 $O(N^2)$ 爆炸）；`ACEsuit/mace#1474`（`cuEquivariance` 算子迁移兼容问题）；`e3nn` 编译耗时 10–30 分钟且内存爆炸 | `pbc_cell_list_neighbor_search`、`cg_channelwise_tensor_product`、`mace_symmetric_contraction`、`so2_equivariant_conv` 与力场反向融合是 MLIP 生死线。 |
| **气象/PDE 大网格带宽墙** | `Aurora` / `Pangu-Weather`（3D 移位窗口 `roll`/`permute` 碎片化访存）；`GraphCast`（二十面体不规则图间接寻址 Memory-bound）；`neuraloperator`（`cuFFT` 无内置截断导致高频数据反复回写 HBM）；`MindEarth`（高分辨率多气压层网格 OOM） | `fno_2d/3d_spectral_conv`（TurboFNO 融合截断）、`real_spherical_harmonic_transform`、`earth_3d_shifted_window_attention`、`transolver_physics_attention`。 |
| **可微物理与长程力场** | MPM P2G 严重 `atomicAdd` 序列化冲突；LBM 极端带宽受限；可微 PCG 展开百步爆显存（需隐式伴随反向）；长程静电 `torch-pme` / `CACE-LES` 成为新一代 MLIP 标配 | `mpm_p2g_g2p_bspline_transfer`、`lbm_d3q19_collision_streaming`、`pme_bspline_charge_spread_gather`、`matrix_free_pcg_spmv_step`。 |

---

## 2. 查重与归并审计记录（Deduplication Log）

### 2.1 明确剔除项（Out-of-Scope / 避免与通用 Bench 重复）
* **通用 DL 算子（已由 CANN Bench Season 2 / KernelBench 覆盖）**：标准 `MatMul`/`GEMM`、`LayerNorm`/`RMSNorm`、`SwiGLU`/`GeLU`、`Softmax`、`Conv2D`/`Conv3D`、`TopK`、`NMS`、标准 `FlashAttention`、`Mamba/SelectiveScan`、`Gather`（定长通用版）。
* **不可独立剥离的系统级外围组件**：整套 LAMMPS/OpenFOAM C++ 仿真主循环、ERA5/MindRecord 磁盘 IO 管道、纯 Python 化学文件解析器。

### 2.2 相似算子归并映射表（多来源 → 单一标准算子）

| 标准算子名（Canonical Op） | 归并前的多源异名实现 | 归并理由 |
| :--- | :--- | :--- |
| `cg_channelwise_tensor_product` | `e3nn.o3.TensorProduct` + `cuEquivariance.ChannelWiseTensorProduct` + `OpenEquivariance` CG TP | 数学本质同为稀疏 Clebsch-Gordan 通道张量积；与 `so2_equivariant_conv` 保持分离（后者将 $O(L^6)$ 降阶为 $O(L^3)$，算法与访存完全不同）。 |
| `pbc_cell_list_neighbor_search` | `vesin` Cell-List + `nvalchemiops.neighbors` + `MindSPONGE.NeighborList` + `torch_cluster.radius_graph` + `nequip` neighbor list | 同为 3D 空间截断邻域搜索，统一要求支持**周期性边界条件（PBC）与最小镜像约定**以区分通用点云 KNN。 |
| `triangle_self_attention` | `DS4Sci_EvoformerAttention` + `cuEquivariance.triangle_attention` + `Protenix TriAttention` + `FastFold` | 同为带 2D Pair Bias 和 Mask 的 Starting/Ending 三角注意力，统一收口并在测例中覆盖非对齐序列长度。 |
| `radial_bessel_cutoff_basis` | `MACE BesselBasis` + `NequIP RadialBasis` + `EquiformerV2 GaussianSmearing` + `PolynomialCutoff` | 均为标量距离 $r_{ij}$ 经径向基展开并乘平滑截断包络的融合前端。 |
| `segmented_scatter_reduce` | `torch_scatter.scatter_add/mean/max` + `PhysicsNeMo.Adjacency` 聚合 + `GraphCast` 边到点聚合 | 统一抽象为 CSR/Offset 变长不规则邻域分段归约，重点考察负载均衡与原子冲突缓解。 |
| `batched_laplacian_autodiff` | `SciKernelBench` L1 各类 1D/2D/3D/高维 Laplacian 变体 | 抽象为维度可配的统一标准算子，通过 `cases.yaml` 覆盖不同维度与网络宽度，避免 84 题冗余膨胀。 |
| `pme_bspline_charge_spread_gather` & `ewald_reciprocal_sum` | `torch-pme` + `MindSPONGE.PME` + `CACE-LES` | 按算法复杂度合理一分为二：小体系直算倒空间求和（`ewald_reciprocal_sum`）vs 大体系 B-spline 网格散布+3D FFT+力插值（`pme_bspline_charge_spread_gather`）。 |

---

## 3. 候选算子池统计全景（共 66 个标准算子，v1.1 补全 FFT 家族与 SciKernelBench 原语）

### 3.1 二维分类矩阵（7 大 AI4Sci 算子簇 × CANN L1–L5 难度）

| 算子簇（Domain） | L1 (Basic) | L2 (Interm.) | L3 (Adv.) | L4 (Complex) | L5 (Challenge) | 小计 | P0 核心 | P1 扩展 | P2 观察 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1. 几何与对称等变** | 1 | 3 | 1 | 4 | 1 | **10** | 6 | 4 | 0 |
| **D2. 生物大分子与高维 Pair 交互** | 0 | 1 | 4 | 4 | 0 | **9** | 5 | 3 | 1 |
| **D3. 神经算子与基础谱变换（含 FFT/NUFFT/DCT/小波）** | 0 | 1 | 7 | 5 | 0 | **13** | 7 | 6 | 0 |
| **D4. 物理约束与高阶自动微分（完整覆盖 SciKernelBench + MindElec）** | 0 | 2 | 6 | 2 | 1 | **11** | 3 | 7 | 1 |
| **D5. 网格、稀疏图与粒子力场** | 2 | 4 | 4 | 3 | 1 | **14** | 6 | 6 | 2 |
| **D6. 电子结构、量子化学与张量网络** | 0 | 0 | 2 | 2 | 1 | **5** | 1 | 3 | 1 |
| **D7. 科学长序列与多组学** | 0 | 0 | 2 | 2 | 0 | **4** | 1 | 1 | 2 |
| **总计** | **3** | **11** | **26** | **22** | **4** | **66** | **29** | **30** | **7** |

> **分布健康度分析**：与华为 `CANN Bench Season 2`（2 / 13 / 27 / 13 / 5）高度同构——L1 精简（3 题），重心落在 **L3–L4（共 48 题，占 73%）** 体现真实科学计算谱变换、高阶导数与模块融合深度，L5 保留 **4 个硬骨头前沿挑战题**。

---

## 4. 66 个标准候选算子详解与选择理由

> 完整结构化表格同步保存在 [`canonical_operators_v1.csv`](./canonical_operators_v1.csv)，便于筛选、排序与后续脚本解析。

### D1. 几何与对称等变（10 个）

| # | 算子名 | 级别 | 优先级 | 核心来源模型 / 定制库 | 瓶颈与方向 | 选择理由 |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- |
| 1 | `radial_bessel_cutoff_basis` | L1 | **P0** | MACE, NequIP, EquiformerV2, DeePMD / `e3nn`, `nvalchemiops` | Memory-bound + 超越函数；Fwd+Bwd | 几乎所有 3D 原子图网络的必经前端，把距离计算、Bessel/sin 展开与多项式平滑截断融合成单核可消除大量中间边张量读写；昇腾 Vector 核友好，适合作为 L1 标杆。 |
| 2 | `spherical_harmonics_3d` | L2 | **P0** | MACE, NequIP, Allegro, EquiformerV2 / `cuEquivariance`, `EquiTriton`, `MindChemistry` | Launch-bound + 寄存器压力；Fwd+Bwd | 3D 等变网络的数学底座（$L_{\max}\le 6$），PyTorch 递归实现碎片化极严重，NVIDIA 与 `EquiTriton` 均专门手写硬编码多项式寄存器内核；极高复用度。 |
| 3 | `wigner_d_rotation` | L2 | **P1** | EquiformerV2, eSCN, UMA / `FAIRChem` | 超越函数 + 重排开销；Fwd+Bwd | 将特征旋转对齐到边局部坐标系的核心步骤，高阶 $L$ 递归三角函数计算与内存重排在 profiling 中占比高，是 $SO(2)$ 等变体系的关键前置算子。 |
| 4 | `irreps_layout_transpose_linear` | L2 | **P1** | MACE, NequIP / `cuEquivariance` | Memory-bound + 布局不连续；Fwd+Bwd | `e3nn` 默认 `mul_ir` 布局导致访存不合并，`cuEquivariance` 专门引入 `TransposeIrrepsLayout` + 等变线性层融合；极具硬件访存优化教学与评测价值。 |
| 5 | `cg_channelwise_tensor_product` | L4 | **P0** | MACE, NequIP, Allegro, DiffDock / `cuEquivariance`, `OpenEquivariance`, `e3nn` | 稀疏耦合 + 极低算术强度；Fwd+Bwd | **整个材料/分子力场领域第一号算子瓶颈**（常占端到端耗时 40%–60%），`cuEquivariance` 与 `OpenEquivariance` 均能做到相对 `e3nn` 5×–10× 加速；必收 P0。 |
| 6 | `cg_fully_connected_tp_conv` | L4 | **P1** | NequIP, DiffDock / `cuEquivariance`, `OpenEquivariance` | 稀疏缩并 + 边聚合融合；Fwd+Bwd | 把全连接 CG 张量积与边到节点图聚合融合成单 Kernel，避免物化巨型边中间特征（防止 OOM），代表“等变+图聚合”高阶融合范式。 |
| 7 | `mace_symmetric_contraction` | L4 | **P0** | MACE（当前最流行通用力场之一）/ `cuEquivariance`, `ACEsuit/mace#1474` | 高阶索引置换 + Bank Conflict；Fwd+Bwd | MACE 多体原子簇展开的核心算子，原生 PyTorch `einsum` 极慢且显存高，`cuEquivariance` 专门为其定制内核；社区使用量极大。 |
| 8 | `so2_equivariant_conv` | L4 | **P0** | eSCN, EquiformerV2, UMA / `FAIRChem#2305` | Launch-bound + 稀疏通道耦合；Fwd+Bwd | 将 $SO(3)$ $O(L^6)$ 降阶为 $SO(2)$ $O(L^3)$ 的代表性新范式，支撑 Meta OC20/OC22 与 UMA 通用力场；原生实现碎片化严重，融合 $S^2$ 激活后加速空间巨大。 |
| 9 | `deepmd_tabulate_descriptor` | L3 | **P1** | DeePMD-kit（诺奖/戈登贝尔级 MD 框架） | 查表插值 + 带宽受限；Fwd+Bwd | 工业界大规模分子动力学推理的杀手锏（用 5 阶多项式查表压缩替代神经网络前向），包含环境描述符与查表核，极具国产/工业科研生态代表性。 |
| 10 | `equivariant_mp_force_backward` | L5 | **P0** | MACE, NequIP, UMA / `FAIRChem#2305`, `MindChemistry` | 二阶导/保守力反向 + 原子写竞争；2nd-order | MLIP 训练与 MD 推理的终极痛点：必须对坐标求导算保守力 $\mathbf{F}=-\nabla_{\mathbf{r}}E$ 及应力张量，训练时还需二阶导；测试端到端前反向联合内核（L5 标杆）。 |

---

### D2. 生物大分子与高维 Pair 交互（9 个）

| # | 算子名 | 级别 | 优先级 | 核心来源模型 / 定制库 | 瓶颈与方向 | 选择理由 |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- |
| 11 | `triangle_multiplicative_update` | L4 | **P0** | AlphaFold2/3, Boltz, OpenFold, Protenix, Chai-1 / `cuEquivariance`, GPU MODE `TriMul` | $O(N^3)$ 缩并 + OOM 显存墙；Fwd+Bwd | **结构生物学第一明星算子**，GPU MODE 专设竞赛赛道，`boltz` 等仓库频繁因 Triton 版本锁和 OOM 报错；高度契合昇腾 Cube 单元，极适合首批合入 CANN Bench。 |
| 12 | `triangle_self_attention` | L4 | **P0** | AlphaFold2/3, Boltz, OpenFold, Protenix#379 / `cuEquivariance`, `DS4Sci` | $O(N^3)$ + 13× 显存峰值；Fwd+Bwd | Evoformer/Pairformer 最大显存黑洞（`DS4Sci` 通过定制核降显存 13×）；结合 `Protenix#379` 专门构造非对齐长度 `S` 与 Mask 边界测例，含金量极高。 |
| 13 | `attention_with_pair_bias` | L3 | **P0** | AlphaFold3, Boltz, Protenix / `cuEquivariance` | Pair Bias 显存搬运；Fwd+Bwd | AF3 扩散模块与 Pairformer 高频调用，`cuEquivariance` 单独提供 PyTorch 定制 CUDA 核；相比通用 FlashAttention 增加了 2D Pair Bias 广播与梯度回传（dBias）。 |
| 14 | `outer_product_mean` | L3 | **P0** | AlphaFold2/3, OpenFold, Boltz, Protenix | 低算术强度 + 4D 中间激活 OOM；Fwd+Bwd | `OpenFold` 与 `LMI4Boltz` 明确指出的显存重灾区，连接 MSA 与 Pair 表示，需要沿序列维做分块规约融合以避免物化 $[B, N_{\text{seq}}, N, N, C]$ 张量。 |
| 15 | `msa_pair_weighted_averaging` | L3 | **P1** | AlphaFold3, Boltz, Protenix | Memory-bound + 门控融合；Fwd+Bwd | AF3 取代旧版 MSA Row Attention 的新核心模块，将 Pair 权重、Softmax、MSA 聚合与门控融合可大幅削减 HBM 读写。 |
| 16 | `invariant_point_attention` | L4 | **P0** | AlphaFold2, OpenFold, FrameDiff, RFDiffusion / `FastFold`, `MindSPONGE` | 多分支融合 + 刚体几何变换；Fwd+Bwd | 蛋白质 3D 骨架生成与折叠模块的核心几何注意力（融合标量注意力 + 3D 刚体局部点欧氏距离衰减），在 `MindSPONGE` 与 `OpenFold` 均有极高使用率。 |
| 17 | `atom_local_window_attention` | L4 | **P1** | AlphaFold3, Boltz, Protenix | 块对角不规则窗口 + 原子级 OOM；Fwd+Bwd | AF3 引入全原子建模（配体/核酸/修饰残基）后特有的 $32\times 128$ 局部窗口交叉注意力，原子数达数万级，是当前生物大分子复合物推理的新瓶颈。 |
| 18 | `fape_rigid_frame_loss` | L3 | **P1** | AlphaFold2, OpenFold, MindSPONGE | 刚体逆变换 + $O(N^2)$ 成对距离显存；Fwd+Bwd | 蛋白质结构训练的核心 SE(3) 不变损失函数，朴素实现需保存全部帧-点成对位移矩阵，融合核可在反向时免物化重算。 |
| 19 | `protein_k_nearest_edge_features` | L2 | **P2** | ProteinMPNN, ESM-IF, FrameDiff | 小算子碎片 + 三角/叉积计算；Forward-only | 蛋白逆折叠模型的基础几何前端（计算骨架 $N, C_\alpha, C, O$ 二面角、局部坐标系与 RBF），融合可消除 Launch 开销。 |

---

### D3. 神经算子与基础谱变换（13 个，含纯 FFT / NUFFT / DCT-DST / 小波 / Chebyshev）

| # | 算子名 | 级别 | 优先级 | 核心来源模型 / 定制库 | 瓶颈与方向 | 选择理由 |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- |
| 20 | `fno_2d_spectral_conv` | L3 | **P0** | FNO, GINO / `neuraloperator`, `PhysicsNeMo`, `DeepKernelBench`, `MindFlow` | 复数 CGEMM + HBM 往返（cuFFT 无内置截断）；Fwd+Bwd | 神经算子领域最经典、使用面最广的层；`TurboFNO` 证明将 RFFT2、低频截断、复数权乘与 IRFFT2 融合在共享内存内可带来数倍加速。 |
| 21 | `fno_3d_spectral_conv` | L4 | **P1** | 3D-FNO / `neuraloperator`, `MindFlow` | 3D 跨步访存 + 复数大张量带宽墙；Fwd+Bwd | 面向 3D 湍流/CFD 仿真，3D FFT 与截断缩并的转置与显存占用比 2D 严苛得多，是测试高维谱方法 Tiling 的绝佳 L4 算子。 |
| 22 | `afno_block_diag_spectral_mlp` | L3 | **P1** | FourCastNet / `DeepKernelBench`, `MindEarth` | 频域块对角矩阵乘 + 软阈值融合；Fwd+Bwd | 用块对角复数 MLP + Soft-Shrinkage 替代全连接谱卷积，是气象大模型 FourCastNet 与 `DeepKernelBench` 的标志性算子。 |
| 23 | `real_spherical_harmonic_transform` | L3 | **P0** | FourCastNet v2 (SFNO) / `NVIDIA torch-harmonics`, `MindEarth` | 经度 FFT + 纬度 Legendre 缩并融合；Fwd+Bwd | **全球气象/地球科学第一标志性算子**，避免传统经纬网格两极奇点；`torch-harmonics` 专门为其维护 CUDA 扩展，非常适合对接 `MindEarth`。 |
| 24 | `vector_spherical_harmonic_transform` | L4 | **P1** | SFNO / `NVIDIA torch-harmonics` | 矢量耦合切向分量 + 双通道 Legendre 变换；Fwd+Bwd | 大气风场/海洋流场是切向矢量场，需同时耦合球面梯度/旋度基函数，计算与访存复杂度高于标量 SHT。 |
| 25 | `disco_spherical_conv` | L4 | **P1** | SFNO-local / `NVIDIA torch-harmonics` | 球面局部不规则稀疏卷积；Fwd+Bwd | 球面上的局部离散-连续卷积（处理局地强对流天气），`torch-harmonics` 专门手写自定义 CUDA 核解决其稀疏权重索引与访存瓶颈。 |
| 26 | `transolver_physics_attention` | L3 | **P0** | Transolver（ICML 2024 爆款 PDE 架构）/ `PhysicsNeMo` | Slice/Deslice 百万网格点带宽受限；Fwd+Bwd | 当前工业 CFD/汽车气动仿真最火的非规则网格 PDE Transformer，将百万网格点软聚类到物理切片 Token 再做注意力，融合 Slice-Attn-Deslice 收益显著且极适配昇腾 Cube/Vector。 |
| 27 | `earth_3d_shifted_window_attention` | L4 | **P0** | Pangu-Weather（华为盘古气象）, Aurora / `MindEarth` | 3D 窗口移位/经度周期卷绕 + 地球位置偏置；Fwd+Bwd | **同时命中微软 Aurora 与华为盘古气象（Pangu-Weather）**！标准 PyTorch 的 3D `roll`/`permute`/掩码切片导致严重 HBM 带宽浪费，融合核对 `MindEarth` 意义重大。 |
| 28 | `batched_rfft_irfft_2d_3d_mixed_radix` | L3 | **P0** | FNO, PME, DFT, 地震/电磁求解器 / `cuFFT`, `CANN ops-fft`, `Metal-Sci` | 蝶形跨步访存 + 转置 HBM 流量 + Mixed-Radix（2/3/5/7）；Fwd+Bwd | **所有谱方法、FNO、PME、DFT 的底层公共底座**！科学网格多为非 2 幂次（如 PME `96/120/144`、气象 `720×1440`），且华为 CANN 专门维护 `ops-fft`（Stockham 矩阵化优化）而 `CANN Bench` 目前零覆盖，极高增量价值。 |
| 29 | `nufft_2d_3d_kaiser_bessel` | L4 | **P0** | CryoDRGN（冷冻电镜）, 深度学习 MRI 重建, 射电天文 / `cufinufft`, `torchkbnufft` | 不规则 Kaiser-Bessel 散布原子冲突 + PyTorch 高级索引瓶颈；Fwd+Bwd | 冷冻电镜（Cryo-EM）、非笛卡尔 MRI 与射电天文的头号瓶颈；行业长期面临 `cufinufft` 快但不可微、`torchkbnufft` 可微但慢的两难，是极佳的 AI4Sci 标志性算子。 |
| 30 | `dct_dst_fast_poisson_solver` | L3 | **P0** | 不可压缩流体压力投影、静电泊松求解 / `MindFlow` | 正交变换 + 频域特征值除法 + 跨步转置；Fwd+Bwd | Neumann/Dirichlet 物理边界条件下的 $O(N\log N)$ 快速泊松求解器，比通用 FFT 省一半显存与算力，规整变换极适配昇腾 Cube/Vector。 |
| 31 | `wavelet_2d_3d_dwt_wno` | L3 | **P1** | Wavelet Neural Operator (WNO), 地震/天文成像 / `PyTorch Wavelets` | 多级跨步滤波器组卷积 HBM 往返；Fwd+Bwd | 当 PDE 含激波或不连续边界时（FNO 周期假设失效），多尺度小波神经算子（WNO）是主流替代方案，需要融合多级 DWT/IDWT 与子带滤波。 |
| 32 | `chebyshev_spectral_diff_transform` | L2 | **P1** | Chebyshev 伪谱 PDE 求解器, 谱元法（SEM） | 低算术强度 + DCT 与谱微分递推融合；Fwd+Bwd | 非周期高精度谱方法与谱元法核心变换（Chebyshev-Gauss-Lobatto 变换 + 谱微分），兼顾 FP64 高精度数值稳定性测试。 |

---

### D4. 物理约束与高阶自动微分（11 个，完整覆盖 SciKernelBench 原语 + 华为 MindElec）

| # | 算子名 | 级别 | 优先级 | 核心来源模型 / 定制库 | 瓶颈与方向 | 选择理由 |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- |
| 33 | `batched_spatial_gradient_jvp` | L2 | **P1** | PINNs, DeepXDE, TorchPhysics / `SciKernelBench (L1)`, `MindFlow` | 自动微分调度开销；Fwd+Bwd | 物理场一阶导数与方向导数（JVP）基础原语，用于评估 Agent 用解析/前向模式替代昂贵反向构图的能力。 |
| 34 | `batched_jacobian_autodiff` | L3 | **P1** | 矢量场 PINNs, 连续介质力学 / `SciKernelBench (L1)`, `pytorch#176077` | $O(D_{\text{out}})$ 反向循环 + `vmap` 编译断层；2nd-order | 完整矢量场 Jacobian 矩阵 $\mathbf{J}_{ij}=\partial u_i/\partial x_j$，直接解决 `vmap + jacrev + compile` 失败问题，是矢量 PDE 的通用底座。 |
| 35 | `normal_derivative_boundary` | L2 | **P1** | Neumann/Robin 边界 PINNs / `SciKernelBench (L1)`, `TorchPhysics`, `MindFlow` | 边界方向导数 JVP 碎片；2nd-order | `SciKernelBench` L1 核心边界原语（$\nabla u_\theta(x)\cdot\mathbf{n}(x)$），热传导/力学载荷边值问题必用，单次前向 JVP 融合加速显著。 |
| 36 | `symmetric_gradient_matrix_divergence` | L3 | **P1** | 固体/弹性力学 PINNs / `SciKernelBench (L1)`, `TorchPhysics` | 耦合张量微分 + 多轮重复求导；2nd-order | 对应固体力学应变张量 $\boldsymbol{\varepsilon}=\frac{1}{2}(\nabla\mathbf{u}+\nabla\mathbf{u}^T)$ 与应力散度 $\nabla\cdot\boldsymbol{\sigma}$，是 `SciKernelBench` 最具工程特色的连续介质力学原语。 |
| 37 | `vector_curl_maxwell_residual` | L3 | **P0** | 华为 `MindElec`, 电磁仿真 PINNs / `TorchPhysics`, `PhysicsNeMo` | 3D 旋度交叉分量求导 + Double-Backward；2nd-order | 补齐 3D 电磁旋度 $\nabla\times\mathbf{E}$ 与 Maxwell 方程残差空白，**直接打通华为 MindScience 五大套件之一的 `MindElec`**。 |
| 38 | `batched_laplacian_autodiff` | L3 | **P0** | PINNs, Deep Ritz / `TorchPhysics`, `SciKernelBench (L1)`, `pytorch#91469` | Double-Backward 编译器不支持 + 计算图爆炸；2nd-order | **直击 `pytorch#91469`（`torch.compile` 无法编二阶导）的核心痛点**！几乎所有二阶 PDE（热传导、泊松、薛定谔、NS）都需要拉普拉斯算子，手写融合核提速惊人。 |
| 39 | `vector_convection_divergence` | L3 | **P1** | Burgers / Navier-Stokes PINNs / `SciKernelBench (L1)`, `MindFlow` | 矢量 Jacobian 多分支导数碎片；2nd-order | 流体力学特有的非线性对流项 $(\mathbf{u}\cdot\nabla)\mathbf{u}$ 与不可压缩散度 $\nabla\cdot\mathbf{u}$，测试多输出矢量场导数共享计算与融合。 |
| 40 | `pinn_navier_stokes_residual` | L4 | **P0** | MindFlow, PhysicsNeMo, TorchPhysics / `SciKernelBench (L2)` | 多层 MLP 前向 + 1/2 阶导 + 方程残差联合融合；2nd-order | 流体 PINN 端到端残差核（借鉴 `SciKernelBench` L2 与“实现诚实度”检查，禁止回退 `autograd.grad`），直接对应华为 `MindFlow` 核心场景。 |
| 41 | `deep_ritz_contact_interface_residual` | L4 | **P1** | Deep Ritz 变分法、接触力学、不连续界面 PDE / `SciKernelBench (L2)`, `TorchPhysics` | 多区域点集拼装 + 罚函数非线性边界；2nd-order | 完整覆盖 `SciKernelBench` L2 中区别于强形式 PDE 的变分能量积分（Deep Ritz）、接触不等式约束与不连续介质界面跳跃问题。 |
| 42 | `forward_mode_laplacian_propagation` | L5 | **P1** | `folx`, LapNet, FermiNet, 高维 PINN | $O(D)$ 维度灾难 + 前向一二阶泰勒传播；2nd-order | 高维空间（如数十上百电子/高维金融/物理 PDE）下传统拉普拉斯彻底失效，Forward Laplacian 通过单次前向同步传播 $(f, \nabla f, \nabla^2 f)$ 破局，属高难前沿 L5 算子。 |
| 43 | `mesh_cotangent_laplacian_gradient` | L3 | **P2** | `PhysicsNeMo-Mesh`, 几何 PDE/FEM 代理模型 | 不规则单形网格拓扑聚集与离散外微分；Fwd+Bwd | 在三角/四面体非结构化网格上直接算离散梯度与余切拉普拉斯（无需神经网络求导），桥接传统 FEM 与 GNN。 |

---

### D5. 网格、稀疏图与粒子力场（14 个）

| # | 算子名 | 级别 | 优先级 | 核心来源模型 / 定制库 | 瓶颈与方向 | 选择理由 |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- |
| 44 | `lennard_jones_coulomb_pair_force` | L1 | **P0** | MindSPONGE, JAX-MD, OpenMM / `Metal-Sci` | 低算术强度 + 截断分支；Fwd+Bwd | 分子动力学最经典的非键相互作用核（LJ + 移位库仑势能与解析力），同时覆盖 `MindSPONGE` 与 `Metal-Sci`，适合做 L1 物理原语基准。 |
| 45 | `bonded_angle_dihedral_force` | L2 | **P1** | MindSPONGE, OpenMM, TorchMD | 3/4 体拓扑 Gather + 三角/叉积 + 力 Scatter；Fwd+Bwd | `MindSPONGE` 在 CUDA 与 Ascend 均专门手写自定义算子的三大成键力（Bond/Angle/Dihedral），考察多体索引抓取与链式法则力分配。 |
| 46 | `dft_d3_bj_dispersion_correction` | L2 | **P1** | MACE-D3, TorchSim / `nvalchemiops` | 配位数链式求导 + 能量/力/应力同步；Fwd+Bwd | NVIDIA `nvalchemiops` 首批推出的核心物理修正核（解析 DFT-D3(BJ) 范德华色散修正），当前几乎所有实战型 MLIP 推理都会叠加它。 |
| 47 | `pbc_cell_list_neighbor_search` | L3 | **P0** | MACE, NequIP#621, DeePMD, TorchSim / `vesin`, `nvalchemiops`, `MindSPONGE`, `Metal-Sci` | 动态空间哈希/排序 + 周期边界；Forward-only | **原子模拟/SPH 推理的隐形第一瓶颈**（`nequip#621` 暴露 $O(N^2)$ 崩溃），全 GPU 驻留 $O(N)$ Cell-List 彻底消除 CPU-GPU 同步，跨库通用性极强。 |
| 48 | `segmented_scatter_reduce` | L2 | **P0** | GraphCast, MACE, MeshGraphNets / `torch-scatter`, `PyG`, `PhysicsNeMo` | 不规则 CSR/Offset 变长归约 + `atomicAdd` 冲突；Fwd+Bwd | 所有科学图网络与粒子力累加的公共底座，与 CANN Bench 现有定长规约完全不同，重点考察 Warp/Shared-Memory 分段规约与负载均衡。 |
| 49 | `fused_edge_graph_attention_sddmm_spmm` | L3 | **P0** | GraphCast, AIFS, MeshGraphNets / `FusedGAT`, `torch-sparse` | 间接寻址 Memory-bound + 边注意力物化；Fwd+Bwd | 二十面体气象网格（GraphCast）与非结构化 CFD 网格（MeshGraphNets）的消息传递主力，融合 SDDMM + Segmented Softmax + SpMM 是 GNN 加速经典战例。 |
| 50 | `stencil_3d_high_order_fd` | L2 | **P0** | MindFlow, 可微 CFD/地震波正演 / `Metal-Sci`, Berkeley Dwarf | 极低算术强度 + Halo 边界缓存复用；Fwd+Bwd | 经典科学计算 Stencil 范式（3D 7/19/27 点高阶有限差分），考察 2.5D/3D Shared Memory（及昇腾 UB）Halo 分块与寄存器复用，极适合对比 Roofline。 |
| 51 | `lbm_d3q19_collision_streaming` | L3 | **P1** | 可微流体仿真 / `Metal-Sci`, `NVIDIA Warp`, `MindFlow` | 极致全局带宽受限 + SoA/AA-pattern 合并访存；Fwd+Bwd | 格子玻尔兹曼（LBM）D3Q19 19 速度分布函数的碰撞与拉式/推式迁移融合，是衡量内存带宽利用率（Bandwidth Roofline）的教科书级算子。 |
| 52 | `mpm_p2g_g2p_bspline_transfer` | L4 | **P1** | 可微固体/颗粒/软体机器人仿真 / `NVIDIA Warp`, `DiffTaichi` | P2G `atomicAdd` 激烈竞争 + 粒子排序局域性；Fwd+Bwd | 物质点法（MPM）双向二次 B-spline 插值（粒子→网格与网格→粒子），是检验 Shared Memory 预归约降原子冲突和反向梯度传递的硬核算子。 |
| 53 | `ewald_reciprocal_sum` | L3 | **P1** | CACE-LES, 长程 MLIP / `torch-pme` | 倒空间波矢双循环 + 复数指数三角计算；Fwd+Bwd | 2025–2026 长程机器学习力场（Latent Ewald Summation）核心层，要求对原子坐标、潜在电荷和晶胞矩阵全可微。 |
| 54 | `pme_bspline_charge_spread_gather` | L4 | **P0** | MindSPONGE, OpenMM, 长程 MLIP / `torch-pme`, `MindSPONGE` | 3D B-spline 散布原子写 + 3D FFT + 力插值；Fwd+Bwd | 大体系分子模拟长程静电的工业标准算法（Particle Mesh Ewald），同时是华为 `MindSPONGE` 重点优化对象与 `torch-pme` 核心，价值极高。 |
| 55 | `matrix_free_pcg_spmv_step` | L4 | **P1** | 可微 FEM/CFD 隐式求解 / `NVIDIA Warp`, `AmgX`, Berkeley Dwarf | 稀疏 SpMV 带宽墙 + 全局 Dot 同步 + 伴随反向；Fwd+Bwd | 隐式 PDE 求解核心（融合 SpMV/无矩阵算子 + AXPY + Dot 规约，以及隐式微分伴随反向），填补传统科学求解器与可微框架间的空白。 |
| 56 | `bvh_spatial_query_barycentric_interp` | L5 | **P2** | GINO, 非结构化跨网格神经算子 / `PhysicsNeMo-Mesh` | 动态树遍历线程分化 + 重心坐标计算；Forward-only | 处理任意 CAD/仿真非结构化网格到潜空间的几何映射，BVH 树遍历在 GPU/NPU 上控制流极复杂，属 L5 挑战级。 |
| 57 | `md_velocity_verlet_fire_step` | L1 | **P2** | TorchSim, MindSPONGE / `nvalchemiops` | 细粒度 Launch-bound；Forward-only | `nvalchemiops` 专门融合的 MD 时间积分与 FIRE 能量最小化步，把多步标量/矢量更新融合成单 Kernel，适合做 L1 轻量化补充。 |

---

### D6. 电子结构、量子化学与张量网络（5 个）

| # | 算子名 | 级别 | 优先级 | 核心来源模型 / 定制库 | 瓶颈与方向 | 选择理由 |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- |
| 58 | `batched_slater_logdet_inverse` | L3 | **P0** | FermiNet, Psiformer, LapNet | Batched 小矩阵（$16\sim 128$）难打满 SM + **FP64 数值稳定**；Fwd+Bwd | 神经网络量子蒙特卡洛（Neural VMC）的核心瓶颈，要求高并行小矩阵 $\log|\det|$ 与逆矩阵/Sherman-Morrison 更新，且对 FP64 精度极其敏感。 |
| 59 | `gaussian_eri_4center_integral` | L5 | **P1** | PySCF-GPU / `gpu4pyscf` | 极高寄存器压力 + 高角动量递归（Boys 函数）；Fwd+Bwd | 量子化学 Hartree-Fock / DFT 最耗时的 4 中心双电子排斥积分，计算密度与控制复杂度堪称科学计算“珠峰”，代表最高难度 L5 量子化学内核。 |
| 60 | `dft_xc_grid_orbital_contraction` | L4 | **P1** | PySCF-GPU, 神经 DFT 泛函 / `gpu4pyscf` | 实空间数值求积网格-轨道缩并 + 带宽受限；Fwd+Bwd | 现代 AI 神经交换关联泛函（Neural XC）与 DFT 耦合的必经算子，将高斯基函数映射到实空间网格并缩并密度/势能，兼具物理与 AI 属性。 |
| 61 | `tensor_network_hyper_contraction` | L4 | **P1** | 量子多体物理 / 神经网络量子态 / `cuQuantum (cuTensorNet)` | 多腿高阶 Einsum + 切片显存复用；Fwd+Bwd | 不同于标准 2D GEMM，张量网络（MPS/PEPS）涉及 4–8 维高阶张量缩并和动态切片，考验极致的张量转置消除与 Cube/Tensor Core 映射。 |
| 62 | `statevector_fused_multiqubit_gate` | L3 | **P2** | 量子电路模拟 / `cuQuantum (cuStateVec)`, `MindQuantum` | 2 的幂次大跨步复数访存；Forward-only | 把多个单/双比特门融合成 Shared Memory 内的多比特融合门（Gate Fusion），大幅减少对 $2^n$ 态矢量的全局内存扫描次数，可直接衔接华为 `MindQuantum`。 |

---

### D7. 科学长序列与多组学（4 个）

| # | 算子名 | 级别 | 优先级 | 核心来源模型 / 定制库 | 瓶颈与方向 | 选择理由 |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- |
| 63 | `flash_fft_long_conv` | L4 | **P0** | Evo 2, HyenaDNA, StripedHyena2 / `FlashFFTConv` | 超长序列（$64\text{K}\sim 4\text{M}$）FFT 带宽墙 + 复数 Tensor Core 矩阵分解；Fwd+Bwd | 基因组基础模型突破百万碱基对上下文的核心发动机，利用矩阵分解把 FFT 搬上 Tensor Core/Cube 并融合点乘与 IFFT，是科学长序列代表性 P0 算子。 |
| 64 | `hyena_short_long_gated_conv` | L3 | **P1** | Evo 2, StripedHyena2, HyenaDNA | 投影 + 短因果卷积 + 逐点门控碎片融合；Fwd+Bwd | StripedHyena2 架构中紧邻长卷积的高频融合块，融合可大幅降低百万长度序列的 HBM 中间激活占用。 |
| 65 | `bi_directional_ssm_scan_genomics` | L4 | **P2** | Caduceus（DNA 反向互补等变 SSM） | 双向 + 反向互补对称扫描融合；Fwd+Bwd | 与通用单向 Mamba（CANN Bench 已有）不同，DNA 双螺旋具有**反向互补等变性（RC-Equivariance）**，需要定制融合双向并行扫描。 |
| 66 | `tridiagonal_batched_thomas_cr_solver` | L3 | **P2** | 隐式 PDE/气象 ADI 方案 / Berkeley Dwarf | 递归串行依赖难以并行；Fwd+Bwd | 传统科学仿真隐式时间步与物理滤波的经典难并行原语，考察 Cyclic Reduction / Parallel Thomas 等 GPU/NPU 并行重构技巧。 |

---

## 5. 面向华为 `CANN Bench` 合入的硬件适配分层建议

结合昇腾 NPU（Ascend 910C / 950PR / 950DT）的 **Cube + Vector 分离架构、显式 GM→L1/UB 搬运、以及当前对 FP64/动态稀疏的支持特点**，建议把这 **29 个 P0 算子**按合入节奏分为两批：

### 第一批（昇腾高适配 / 优先冲击 `CANN Bench` AI4Sci Track，18 个 P0）
> 特点：规则或半规则张量、FP16/BF16/FP32 主导、Cube/Vector 融合收益极高，在 CUDA 和 Ascend 上都能做出亮眼加速比。
* **生物大分子（5）**：`triangle_multiplicative_update`、`triangle_self_attention`、`attention_with_pair_bias`、`outer_product_mean`、`invariant_point_attention`
* **气象、神经算子与基础谱变换（6）**：`fno_2d_spectral_conv`、`real_spherical_harmonic_transform`、`transolver_physics_attention`、`earth_3d_shifted_window_attention`、`batched_rfft_irfft_2d_3d_mixed_radix`（直连 `CANN ops-fft`）、`dct_dst_fast_poisson_solver`
* **几何/物理/电磁/网格（6）**：`radial_bessel_cutoff_basis`、`spherical_harmonics_3d`、`lennard_jones_coulomb_pair_force`、`stencil_3d_high_order_fd`、`pinn_navier_stokes_residual`、`vector_curl_maxwell_residual`（直连 `MindElec`）
* **基因组长序列（1）**：`flash_fft_long_conv`

### 第二批（硬核科学挑战 / 牵引 CANN 与编译器演进，11 个 P0）
> 特点：高度不规则稀疏、动态邻域、非均匀散布、二阶自动微分、原子冲突或 FP64 刚需，最能体现 AI4Sci 相对通用 DL 的本质难度差异。
* **稀疏等变与保守力（4）**：`cg_channelwise_tensor_product`、`mace_symmetric_contraction`、`so2_equivariant_conv`、`equivariant_mp_force_backward`
* **不规则图、粒子力场与非均匀谱变换（5）**：`pbc_cell_list_neighbor_search`、`segmented_scatter_reduce`、`fused_edge_graph_attention_sddmm_spmm`、`pme_bspline_charge_spread_gather`、`nufft_2d_3d_kaiser_bessel`
* **高阶导与量子化学（2）**：`batched_laplacian_autodiff`、`batched_slater_logdet_inverse`
