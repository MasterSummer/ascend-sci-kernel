# `ascend-sci-kernel`（ASK）基准总览

> **仓库地址**：https://github.com/MasterSummer/ascend-sci-kernel  
> **定位**：面向 AI for Science 的跨硬件算子基准（`ascend-sci-kernel`，简称 **ASK**），计划接入华为官方 **`CANN Bench`**。  
> **题集口径**：初筛调研 79 题 → 为 100% 兼容 `CANN Bench` 纯 PyTorch 在线评测规范，将 10 道仅含 C/C++/CUDA 上游库的算子移入库存（[`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)）→ **主基准共 69 题（64 题昇腾原生精度主线 + 5 题强依赖 FP64 拓展暂缓）**，完整清单见 [`catalog/operators_v2.csv`](../catalog/operators_v2.csv)。

---

# 一、Task

**一句话：算子怎么选，怎么分类**

## 1. 算子分类

正交三维体系：**难度等级 × 数学范式（单选目录） + 应用领域（多标签）**

### 难度等级（对齐 `CANN Bench` 硬件计算单元口径）
- **L1**（4 题）：单原语 / 局部单点运算、**纯 Vector Core**（逐元素 / 激活）
- **L2**（9 题）：多步骤复合、**纯 Vector Core（严禁含矩阵乘 Cube）**（规约 / 归一化 / 索引 / 纯 Vector 蝶形 / 局部 Stencil）
- **L3**（31 题）：**Cube + Vector** 混合，或复杂多维 Tiling / 排序重排
- **L4**（20 题）：单 Kernel 内的 **Cube + Vector 深度融合流水线**（多算子长链路协同）
- **L5**（5 题）：非静态规则流水线（**有状态递推 / 动态稀疏 / 多阶段强耦合 / 数据驱动控制流**）

### 数学范式（主基准 69 题）
- **`M1_Spectral_FFT`**（17 题，★旗舰；15 主线 + 2 FP64 拓展）：**频域与谱变换**（Mixed-Radix 蝶形、Stockham 矩阵化上 Cube、DCT/DST、FNO、SHT、FlashFFTConv、PME）
- **`M2_Autodiff_PDE_PINN`**（19 题，★旗舰；18 主线 + 1 FP64 拓展）：**高阶自动微分与物理残差**（解析导数融合、JVP / Laplacian、强形式 / 变分 / 反问题 PDE 与 ODE）
- **`M3_Equivariant_Tensor`**（9 题，9 主线）：**对称群等变与高阶张量缩并**（球谐基、Wigner-D、Clebsch-Gordan 稀疏路径与 $SO(2)$ 卷积）
- **`M4_HighDim_SciAttention`**（13 题，13 主线）：**科学高维交互与物理注意力**（2D Pair 三角更新 / 注意力、3D 刚体 IPA、球面移位窗口、百万网格物理切片）
- **`M5_Mesh_Particle_Sparse`**（10 题，9 主线 + 1 FP64 拓展）：**网格、粒子力场与稀疏数值**（3D Stencil / LBM、CSR 图聚合与 SDDMM+SpMM、LJ / 成键力、Ewald 倒空间、批量三对角）
- **`M6_SciLinAlg_Quantum`**（1 题，FP64 拓展暂缓）：**科学小矩阵线代与量子计算**（Batched Slater 行列式 $\log|\det|$ 与求逆）

### 应用领域（多标签）
- **物理场与宏观仿真**：`Fluid`（流体 CFD）、`Weather`（气象气候）、`SolidMechanics`（固体力学）、`Electromagnetics`（电磁波场）、`Heat`（热传导）、`GeneralPDE`（通用 PDE）
- **微观物质与分子体系**：`Chemistry`（计算化学）、`Materials`（晶体 / 催化材料）、`MD`（分子动力学）、`Quantum`（量子化学 / 物理）
- **生命科学与天文**：`StructuralBio`（结构生物 / 蛋白）、`Genomics`（超长基因组）、`Astronomy`（射电天文 / 宇宙学）
- **华为生态套件映射**（`mindscience_suites`）：`MindFlow`、`MindSPONGE`、`MindChemistry`、`MindEarth`、`CANN_ops-fft`、`MindElec`、`General_AI4Sci`

## 2. 算子筛选

### 广度
- **18 个大厂与开源定制算子库初筛**：
  - **NVIDIA CUDA-X / AI4Sci**：`cuEquivariance`、`torch-harmonics`、`PhysicsNeMo` (`PhysicsNeMo-Mesh`)、`nvalchemiops` (ALCHEMI)、`NVIDIA Warp`、`cuQuantum`
  - **华为昇腾生态**：`MindScience`（`MindSPONGE` / `MindFlow` / `MindEarth` / `MindChemistry` / `MindElec` / `MindQuantum`）+ **`CANN ops-fft`**（Stockham 矩阵化 NPU FFT）
  - **开源科学算子库**：`neuraloperator` (`TurboFNO`)、`OpenEquivariance`、`EquiTriton`、`e3nn`、`DeePMD-kit`、`vesin`、`torch-pme`、`DeepSpeed4Science`、`OpenFold` / `FastFold`、`FlashFFTConv`、`cufinufft`、`gpu4pyscf`、`folx`、`PyG` / `torch-scatter`
- **已有科学 Benchmark 与经典计算范式查重**：
  - 完整审计 `CANN Bench Season 2`、`SciKernelBench`、`VitaKernels`、`DeepKernelBench`、`Metal-Sci`、`GPU MODE BioML (TriMul)` 及 `Berkeley 13 Dwarfs`，剔除通用 DL 算子。
  - 注：`CANN Bench Season 2` 的 `level4` 已收录单向 1D 因果长卷积 `fft_conv`（纯 FP32 蝶形），ASK 重点补齐 **2D/3D Mixed-Radix、Stockham 矩阵化上 Cube、FNO / SHT / PME 等多维科学谱算子**，与官方形成互补。

### 精度
- **顶流开源模型与顶刊 / 顶会代表工作溯源**：
  - 初筛 79 题（主基准定稿 69 题）全部绑定至经核实的知名代表工作（覆盖 *Nature*、*Science*、*Nature Methods*、*Nature Machine Intelligence*、*ICML*、*NeurIPS*、*ICLR*、*SC* 等，详见 [`docs/operator_domains_and_works.md`](./operator_domains_and_works.md)）。
- **真实 GitHub Issues 与编译器断层痛点**：
  - `pytorch/pytorch#91469`（AOTAutograd 不支持 double backward）、`#176077`（`vmap+compile+jvp` 失败）、`#204825`（自定义 `autograd.Function` 二阶导静默丢项）
  - `bytedance/Protenix#379`（TriAttention 非对齐长度 `S` 下反向 `NaN` 梯度与 mask 哨兵 Bug）、`jwohlwend/boltz` / `chai-1` / `openfold`（2000+ 残基 Pair 显存墙与 Triton 版本锁）
  - `facebookresearch/fairchem#2305`（UMA 批量推理 Launch-bound 与大体系 MD OOM）、`mir-group/nequip#621`（非周期邻域 $O(N^2)$ 爆炸）、`ACEsuit/mace#1474`（`cuEquivariance` 算子迁移问题）

---

# 二、CASE

**一句话：Case 怎么制定的**

目前每道算子固定为 **50 条测例 = 20 条 Public + 30 条 Hidden**，采用「**Public 对标华为 `CANN Bench` + Hidden 对标华为 `NPUKernelBench`**」的方案。测例文件**只描述输入几何、精度、数值范围与随机种子，绝不写入硬件实测耗时或 HAP 锚点**（与芯片型号彻底解耦）。

### 1. Public 测例（20 条 / 题，参考 `CANN Bench`）
同时维护 `cases.yaml`（`public_cases`）与严格同步的 `cases.csv`（8 列：`operator, case_id, name, dtype, params, value_range, seed, note`），按**四维正交压力矩阵**覆盖（每类 5 条）：
- **对齐尺寸梯度（5 条）**：从 S → M → L → XL，同时覆盖片上缓存敏感的小尺寸与吃满带宽的大尺寸；
- **非对齐与科学网格（5 条）**：`2^k±1`、质数维度、非 512B 对齐尾维，以及真实物理 / 气象网格（如 `181×181`、`120`、`360`、`720`）；
- **极端数值域 `value_range`（5 条）**：极小值、非对称区间、全零 `[0.0, 0.0]`、宽动态范围、FP16/BF16 安全范围，用来抓溢出、除零和精度退化；
- **多精度与属性组合（5 条）**：按算子数值敏感度配置精度（矩阵 / 融合 / 逐元素类覆盖 `float32 / bfloat16 / float16`，对精度敏感的长 FFT 蝶形与高阶微分主测 `float32`），并覆盖不同激活函数、截断模式、网络深度 / 空间维度等属性组合。

### 2. Hidden 测例（30 条 / 题，参考 `NPUKernelBench`）
开发期暂存于 `cases.yaml` 的 `hidden_cases`（附全局唯一 `uuid`），**正式接入 `CANN Bench` 榜单时由服务端隔离托管（可按官方标准扩至 80 条）**，用于防止 Agent 过拟合公开测例或硬编码 shape：
- **由轻到重（light-to-heavy）宽谱排布**：从极小退化边界（如 `B=1` 极小尺寸）一路过渡到密集的任意非对齐 batch / 维度，再到重负载生产规模，检验真实泛化能力。

---

# 三、Golden Standard

**一句话：参考答案怎么来、怎么用**

为了 100% 兼容华为 `CANN Bench`，主基准只收录**上游自带纯 PyTorch 参考实现**的算子（69 题；仅含 C/C++/CUDA 库的 10 题移入库存 [`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)，不列入主基准）。

- **参考来源**：直接取自权威开源仓库自带的纯 PyTorch 代码（如 `neuraloperator`、`TorchPhysics`、`torch-harmonics`、`PyTorch` 官方库），去掉第三方依赖，记录对应仓库与 Commit 版本号。
- **测精度（跑在 CPU，FP64）**：与华为 `CANN Bench` 默认策略（`fp64_cpu`）一致，把输入升到 **FP64 在 CPU 上现场算出标准答案**，再和昇腾 NPU 上待测算子的输出比误差——避免参考代码自身在低精度 NPU 上溢出算歪，同时支持隐藏测例和防作弊随机输入现场重算。
- **测性能（跑在昇腾 NPU，原精度）**：把同一份 PyTorch 代码放到 **昇腾 NPU 上用原精度（`FP32 / BF16 / FP16`）** 跑出耗时作为速度基线（有 CANN 官方算子时同步对比官方算子），不和 CPU 比快慢，并结合硬件理论速度上限（HAP）评分。
- **AI4Sci 专属防作弊红线**：底层 FFT 题禁止直接透传调用 `torch.fft` / `aclnnFft`（仅作速度基线）；PINN 微分题借鉴 `SciKernelBench` 做诚实度检查，禁止回退 `torch.autograd.grad` 偷懒。
