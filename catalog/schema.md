# `operators_v2.csv` 字段字典与枚举规范

本文件定义了 [`operators_v2.csv`](./operators_v2.csv) 的 22 个标准字段，用于将**底层计算数学范式**、**上层科学应用域**、**知名工作溯源**与**华为 CANN Bench / MindScience 适配属性**彻底解耦。

| # | 字段名 | 类型 / 枚举约定 | 说明 |
| :-: | :--- | :--- | :--- |
| 1 | `op_id` | `M{1..6}-L{1..5}-{NN}` | 规范唯一编号（如 `M1-L3-02`），一眼识别数学范式与难度级别。 |
| 2 | `op_name` | `snake_case` | 唯一标准算子名，与未来 `tasks/<math_category>/<cann_level>/<op_name>/` 目录名严格一致。 |
| 3 | `math_category` | `M1_Spectral_FFT` \| `M2_Autodiff_PDE_PINN` \| `M3_Equivariant_Tensor` \| `M4_HighDim_SciAttention` \| `M5_Mesh_Particle_Sparse` \| `M6_SciLinAlg_Quantum` | **主分类（单选）**：按计算数学与硬件优化范式归类，确保各算子归属唯一、无交叉打架。 |
| 4 | `sub_family` | 细分族标签 | 各主分类下的二级归组（例如 M1 下分 `Core_FFT`、`NonUniform_Orthogonal`、`Neural_Spectral_Fusion`、`Physics_FFT_Coupled`；M2 下分 `PINN_Primitive`、`1st_Order_Deriv`、`2nd_Order_Deriv`、`PDE_Residual_Strong`、`Variational_Inverse_ODE`）。 |
| 5 | `track` | `Flagship_FFT` \| `Flagship_PINN` \| `Ecosystem_Core` | 项目路线角色：区分两大重点深挖旗舰线与其他生态广度核心。 |
| 6 | `cann_level` | `L1` \| `L2` \| `L3` \| `L4` \| `L5` | 严格对齐华为 `CANN Bench` 硬件计算单元五级体系：L1 纯 Vector 单原语、L2 纯 Vector 复合（严禁矩阵乘 Cube）、L3 Cube+Vector/复杂多维 Tiling、L4 Cube–Vector 深度融合流水线、L5 有状态递推/动态稀疏/多阶段强耦合/数据驱动控制流。 |
| 7 | `priority` | `P0` \| `P1` \| `P2` | 研发排期：`P0` 首批核心必做，`P1` 第二批高价值扩展，`P2` 前沿观察池。 |
| 8 | `scope_status` | `Core_NPU_Native` \| `Extended_FP64_Deferred` | 当前执行范围：`Core_NPU_Native`（64 题）为昇腾原生精度主线；`Extended_FP64_Deferred`（5 题）为强依赖 FP64 拓展题，**当前暂不做**。仅含 C/C++/CUDA 上游库的 10 题已移入库存表 [`operators_backlog_non_pytorch.csv`](./operators_backlog_non_pytorch.csv)，不列入主基准。 |
| 9 | `science_domains` | 分号 `;` 分隔多标签 | 覆盖的科学应用领域：`Fluid`, `Weather`, `Materials`, `Chemistry`, `MD`, `StructuralBio`, `BioImaging`, `Genomics`, `Electromagnetics`, `SolidMechanics`, `Heat`, `Quantum`, `Astronomy`, `GeneralPDE`。 |
| 10 | `application_scenarios` | 中文场景描述 | 该算子可落地的具体跨学科科研与工业应用场景。 |
| 11 | `mindscience_suites` | 分号 `;` 分隔多标签 | 对应的华为生态落点：`CANN_ops-fft`, `MindFlow`, `MindElec`, `MindEarth`, `MindSPONGE`, `MindChemistry`, `MindQuantum`, `General_AI4Sci`。 |
| 12 | `ascend_batch` | `Batch1_NPU_Friendly` \| `Batch2_NPU_Challenge` | 面向华为 `CANN Bench` 的分批合入建议：`Batch1` 规则/融合友好、易出亮眼加速比；`Batch2` 稀疏/动态/高阶导/FP64 硬骨头、用于牵引 CANN 演进。 |
| 13 | `golden_mode` | `Mode_A` \| `Mode_A_CacheLarge` | 金标准获取方式（主基准 100% 为零外部依赖的纯 PyTorch 在线 `golden.py`，兼容华为 `CANN Bench`）：`Mode_A` 直接在 CPU FP64 在线现算；`Mode_A_CacheLarge` 同样为纯 PyTorch 在线 `golden.py`，仅提示超大测例可在本地调试时可选缓存。仅含 C/C++/CUDA 库（`Mode_B`）的 10 个算子已移入库存表不列入主基准。 |
| 14 | `compute_pattern` | `Cube_Bound` \| `Vector_Bound` \| `Memory_Bound` \| `Launch_Bound` \| `Irregular_Sparse` \| `Hybrid_Cube_Vector` | 底层硬件执行特征，指导 CUDA Shared Memory / Tensor Core 与 Ascend UB / Cube 优化方向。 |
| 15 | `grad_requirement` | `Forward_Only` \| `Fwd_Bwd` \| `2nd_Order_Autodiff` \| `Implicit_Adjoint` | 自动微分/反向要求；其中 `2nd_Order_Autodiff` 需配合诚实度审计，禁止回退 `torch.autograd.grad`。 |
| 16 | `dtypes` | 精度列表 | 典型数值精度（主线为 `FP16/BF16`, `FP32`, `Complex64`；拓展区保留 `FP64`, `Complex128`）。 |
| 17 | `typical_shapes` | 规模描述 | 真实模型的典型张量尺度，后续直接用于编写 `cases.yaml` 的 Public 与 Hidden 测例。 |
| 18 | `source_models` | 逗号分隔 | 真实开源 AI4Sci 标杆模型溯源。 |
| 19 | `landmark_work` | 论文/系统 + 顶刊/顶会年份 + 用途 | 最具代表性的知名工作（如 `AlphaFold 3 (Nature 2024)`、`Pangu-Weather (Nature 2023)`、`TurboFNO (SC 2025)`、`Forward Laplacian (NMI 2024)` 等）。 |
| 20 | `reference_libs_issues` | 逗号分隔 | 已有大厂/社区定制加速库、已有 Benchmark 或真实 GitHub Issue 证据。 |
| 21 | `math_core` | 一句话公式/算法 | 算子的数学定义与核心计算流程。 |
| 22 | `selection_rationale` | 中文说明 | 选择理由、查重结论及与通用 Benchmark 的差异化价值。 |
