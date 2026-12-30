# `ascend-sci-kernel`（ASK）基准总览

> **仓库地址**：https://github.com/MasterSummer/ascend-sci-kernel ｜ **项目网页**：https://mastersummer.github.io/ascend-sci-kernel/  
> **定位**：面向 AI for Science 的跨硬件算子基准（`ascend-sci-kernel`，简称 **ASK**），对齐并计划接入华为官方 **`CANN Bench`** 与 **SEAM**。  
> **题集口径（`v1.1`）**：在 `v0.1`（初筛 79 题 → 69 题主基准）的基础上，又补充调研了多领域真实开源库并去重扩充，同时把原先库存中 2 道找到纯 PyTorch 上游实现的算子转正 → **当前主基准共 87 题（82 题昇腾原生精度主线 + 5 题强依赖 FP64 拓展暂缓）**，完整清单见 [`catalog/operators_v2.csv`](../catalog/operators_v2.csv)；另 8 道仅含 C/C++/CUDA 上游库的算子保留在库存 [`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)，不列入主基准。  
> **说明**：本文是全库主文档，讲清最核心的「算子怎么选」「Case 怎么定」「参考答案与评测怎么做」；具体大表、逐题数据和审计报告统一放在文末「补充资料」里按需查看。

---

# 一、Task

**一句话：算子怎么选，怎么分类**

## 1. 算子分类

正交三维体系：**难度等级 × 数学范式（单选目录） + 应用领域（多标签）**

### 难度等级（对齐 `CANN Bench` 硬件计算单元口径）
- **L1**（4 题；4 主线）：单原语 / 局部单点运算、**纯 Vector Core**（逐元素 / 激活）
- **L2**（11 题；10 主线 + 1 FP64 拓展）：多步骤复合、**纯 Vector Core（严禁含矩阵乘 Cube）**（规约 / 归一化 / 索引 / 纯 Vector 蝶形 / 局部 Stencil）
- **L3**（42 题；40 主线 + 2 FP64 拓展）：**Cube + Vector** 混合，或复杂多维 Tiling / 排序重排
- **L4**（24 题；23 主线 + 1 FP64 拓展）：单 Kernel 内的 **Cube + Vector 深度融合流水线**（多算子长链路协同）
- **L5**（6 题；5 主线 + 1 FP64 拓展）：非静态规则流水线（**有状态递推 / 动态稀疏 / 多阶段强耦合 / 数据驱动控制流**）

### 数学范式（主基准 87 题）
- **`M1_Spectral_FFT`**（20 题，★旗舰；18 主线 + 2 FP64 拓展）：**频域与谱变换**（Mixed-Radix 蝶形、Stockham 矩阵化上 Cube、DCT/DST、FNO、SHT、NUFFT、Radon CT 滤波反投影、STFT、FlashFFTConv、PME）
- **`M2_Autodiff_PDE_PINN`**（22 题，★旗舰；21 主线 + 1 FP64 拓展）：**高阶自动微分与物理残差**（解析导数融合、JVP / Forward Laplacian、DeepONet、KAN、强形式 / 变分 / 反问题 PDE、Neural ODE / SDE）
- **`M3_Equivariant_Tensor`**（13 题，13 主线）：**对称群等变与高阶张量缩并**（球谐基、Wigner-D、Clebsch-Gordan 稀疏路径、$SO(2)$ 卷积、MACE / AEV / EGNN / UMA MOLE 与 $SO(3)/SE(3)$ 李群）
- **`M4_HighDim_SciAttention`**（15 题，15 主线）：**科学高维交互与物理注意力**（AF2/AF3 2D Pair 三角更新 / 注意力、3D 刚体 IPA、盘古/Aurora 3D 移位窗口、百万网格 Transolver、Enformer、Hyena、球面 S2 注意力）
- **`M5_Mesh_Particle_Sparse`**（16 题；15 主线 + 1 FP64 拓展）：**网格、粒子力场与稀疏数值**（Deepwave 地震波 FDTD+PML、DFT-D3、3D Stencil / LBM、nnU-Net 3D 卷积、Sinkhorn 最优传输、单细胞 ZINB、CSR 图聚合、LJ / 成键力、Ewald 倒空间、批量三对角）
- **`M6_SciLinAlg_Quantum`**（1 题，FP64 拓展暂缓）：**科学小矩阵线代与量子计算**（Batched Slater 行列式 $\log|\det|$ 与求逆）

### 应用领域（多标签）
- **物理场与宏观仿真**：`Fluid`（流体 CFD）、`Weather`（气象气候）、`SolidMechanics`（固体力学）、`Electromagnetics`（电磁波场）、`Seismology`（地震波 / 地球物理）、`Heat`（热传导）、`GeneralPDE`（通用 PDE）
- **微观物质与分子体系**：`Chemistry`（计算化学）、`Materials`（晶体 / 催化材料）、`MD`（分子动力学）、`Quantum`（量子化学 / 物理）
- **生命科学、医学影像与天文**：`StructuralBio`（结构生物 / 蛋白）、`Genomics`（超长基因组 / 单细胞）、`MedicalImaging`（CT / MRI / 3D 医学分割）、`Astronomy`（射电天文 / 宇宙学）
- **华为生态套件映射**（`mindscience_suites`）：`MindFlow`、`MindSPONGE`、`MindChemistry`、`MindEarth`、`CANN_ops-fft`、`MindElec`、`General_AI4Sci`

## 2. 算子筛选

### 建设方法：业界四步流水线
为了避免算子基准“按论文公式拍脑袋手写、和真实模型脱节、单算子看着快但回插没效果”，我们把 `v0.1`（69 题）冻结为初版后，升级为工业界标准的**四步流水线**来持续打磨 `v1.1`（82 主线题）与真机评测：

| 步骤 | 做什么 | 当前状态 |
| :--- | :--- | :--- |
| **Step 1：选真实模型与高影响力开源库** | 锁定真实在用的开源仓库和 40 位 Commit SHA，用引用、下载量和跨库复现次数去重筛题 | **已完成**（32 仓库，82 主线题） |
| **Step 2：端到端 Profiling 与真实尺寸抓包** | 在代表模型（如 FNO / FourCastNet / OpenFold / MACE / Deepwave）上跑 `torch.profiler` 和 Hook，验证热点占比并采集真实 `shape / dtype / value_range` | **待真机补齐** |
| **Step 3：上游源码 1:1 抽离与对拍** | 直接按锁定 Commit 的上游真实 `.py` 逐行抽离零依赖 `golden.py`，在 FP64 下与原仓库代码 1:1 核对误差并写入 `provenance.yaml` | **已完成 48 / 82 题**（中位误差 `1.87e-16`） |
| **Step 4：昇腾真机实测与端到端回插** | 在昇腾 NPU 上采全量 82 题基线、评测 SEAM 与多 Agent 能力，并将生成算子回插原模型验证真实端到端加速 | **下一步进行**（SEAM 82/82 接口已打通） |

> 详细建库记录见 [`v1_pipeline_stage1_models.md`](./v1_pipeline_stage1_models.md)。

### 广度
- **32 个主流大厂与开源科学计算库初筛（锁定 40 位 Commit SHA）**：
  - **NVIDIA CUDA-X / AI4Sci**：`cuEquivariance`、`torch-harmonics`、`PhysicsNeMo` (`PhysicsNeMo-Mesh`)、`nvalchemiops` (ALCHEMI)、`NVIDIA Warp`、`cuQuantum`
  - **华为昇腾生态**：`MindScience`（`MindSPONGE` / `MindFlow` / `MindEarth` / `MindChemistry` / `MindElec` / `MindQuantum`）+ **`CANN ops-fft`**（Stockham 矩阵化 NPU FFT）
  - **各领域真实在用的开源科学库**：`neuraloperator` (`TurboFNO`)、`OpenEquivariance`、`EquiTriton`、`e3nn`、`MACE`、`FAIRChem`、`TorchANI`、`torch-sim`、`tad-dftd3`、`DeePMD-kit`、`vesin`、`torch-pme`、`DeepSpeed4Science`、`OpenFold` / `Boltz` / `ProteinMPNN`、`FlashFFTConv`、`torchkbnufft`、`deepwave`、`nnU-Net`、`scvi-tools`、`geomloss`、`torchdiffeq` / `torchsde`、`folx`、`PyG` / `torch-scatter`
- **已有科学 Benchmark 与经典计算范式查重**：
  - 完整审计 `CANN Bench Season 2`、`SciKernelBench`、`VitaKernels`、`DeepKernelBench`、`Metal-Sci`、`GPU MODE BioML (TriMul)` 及 `Berkeley 13 Dwarfs`，剔除通用 DL 算子，也不靠把同一个算子拆成不同维度/尺寸来凑题数（详细筛选门槛与去重记录见 [`design_report_v2.md`](./design_report_v2.md)）。
  - 注：`CANN Bench Season 2` 的 `level4` 已收录单向 1D 因果长卷积 `fft_conv`（纯 FP32 蝶形），ASK 重点补齐 **2D/3D Mixed-Radix、Stockham 矩阵化上 Cube、FNO / SHT / NUFFT / PME 等多维科学谱算子**，与官方形成互补。

### 精度
- **顶流开源模型与顶刊 / 顶会代表工作溯源**：
  - 全部主基准题目均绑定至经核实的知名代表工作（覆盖 *Nature*、*Science*、*Nature Methods*、*Nature Machine Intelligence*、*ICML*、*NeurIPS*、*ICLR*、*SC* 等，详见 [`operator_domains_and_works.md`](./operator_domains_and_works.md)）。
- **真实 GitHub Issues 与编译器断层痛点**：
  - `pytorch/pytorch#91469`（AOTAutograd 不支持 double backward）、`#176077`（`vmap+compile+jvp` 失败）、`#204825`（自定义 `autograd.Function` 二阶导静默丢项）
  - `bytedance/Protenix#379`（TriAttention 非对齐长度 `S` 下反向 `NaN` 梯度与 mask 哨兵 Bug）、`jwohlwend/boltz` / `chai-1` / `openfold`（2000+ 残基 Pair 显存墙与 Triton 版本锁）
  - `facebookresearch/fairchem#2305`（UMA 批量推理 Launch-bound 与大体系 MD OOM）、`mir-group/nequip#621`（非周期邻域 $O(N^2)$ 爆炸）、`ACEsuit/mace#1474`（`cuEquivariance` 算子迁移问题）、`Ascend/pytorch#52/#85/#194`（昇腾 NPU 复数 FFT 与科学算子缺口）

### 权威性与真实使用背书
为了证明选出来的这 82 道题确实重要、且真正在学术和工业界高频使用（而不是冷门或刷 Star 的玩具库），我们对所有题目做了三项量化统计：
- **跨库重复出现次数**：82 道主线算子在独立开源库、顶刊模型和基准中累计出现 **443 次**，平均每道题在 **5.40 个独立项目**里都会用到，**97.6%（80/82）** 至少出现在 4 个项目中（例如 `triangle_self_attention` 跨 11 个蛋白/结构生物库）。详见 [`operator_importance_endorsement.md`](./operator_importance_endorsement.md)。
- **大厂手写加速核实证**：其中 **57 / 82（69.5%）** 已经有 NVIDIA、Microsoft、OpenMM、Deepwave、TorchANI 或华为等专门手写过 CUDA / Triton / AscendC 加速核，说明它们本身就是真实性能瓶颈。
- **论文引用与真实下载量验活**：锁定的 32 个上游仓库共 **69,884★**；仅 12 篇代表论文 OpenAlex 实测引用超 **15.27 万次**，核心 PyPI 包近 30 天真实下载超 **350 万次**（如 `torchsde` 196 万、`torchdiffeq` 96.8 万、`e3nn` 65.2 万、`nnUNet` 23.4 万、`MACE` 17.5 万、`deepwave` 3.1 万）。详见 [`authority_quant_summary.md`](./authority_quant_summary.md) 与 [`live_usage_audit_32_repos.md`](./live_usage_audit_32_repos.md)。

---

# 二、CASE

**一句话：Case 怎么制定的**

目前每道算子固定为 **50 条测例 = 20 条 Public + 30 条 Hidden**（82 道主线题共 **4,100 条测例**），采用「**Public 对标华为 `CANN Bench` + Hidden 对标华为 `NPUKernelBench`**」的方案。测例文件**只描述输入几何、精度、数值范围与随机种子，绝不写入硬件实测耗时或 HAP 锚点**（与芯片型号彻底解耦）。

### 1. Public 测例（20 条 / 题，参考 `CANN Bench`）
同时维护 `cases.yaml`（`public_cases`）与严格同步的 `cases.csv`（8 列：`operator, case_id, name, dtype, params, value_range, seed, note`），按四个维度覆盖（每类 5 条）：
- **对齐尺寸梯度（5 条）**：从 S → M → L → XL，同时覆盖片上缓存敏感的小尺寸与吃满带宽的大尺寸；
- **非对齐与科学网格（5 条）**：`2^k±1`、质数维度、非 512B 对齐尾维，以及真实物理 / 气象网格（如 `181×181`、`120`、`360`、`720`）；
- **极端数值域 `value_range`（5 条）**：极小值、非对称区间、全零 `[0.0, 0.0]`、宽动态范围、FP16/BF16 安全范围，用来抓溢出、除零和精度退化；
- **多精度与属性组合（5 条）**：按算子数值敏感度配置精度（矩阵 / 融合 / 逐元素类覆盖 `float32 / bfloat16 / float16`，对精度敏感的长 FFT 蝶形与高阶微分主测 `float32`），并覆盖不同激活函数、截断模式、网络深度 / 空间维度等属性组合。

### 2. Hidden 测例（30 条 / 题，参考 `NPUKernelBench`）
开发期暂存于 `cases.yaml` 的 `hidden_cases`（附全局唯一 `uuid`），**正式接入 `CANN Bench` 榜单时由服务端隔离托管（可按官方标准扩至 80 条）**，用来防止 Agent 过拟合公开测例或硬编码 shape：
- **由轻到重（light-to-heavy）宽谱排布**：从极小退化边界（如 `B=1` 极小尺寸）一路过渡到密集的任意非对齐 batch / 维度，再到重负载生产规模，检验真实泛化能力。

---

# 三、Golden Standard

**一句话：参考答案怎么来、怎么用**

为了 100% 兼容华为 `CANN Bench`，主基准只收录**上游自带纯 PyTorch 参考实现**的算子（87 题，其中 82 题昇腾原生主线已全量落地；仅含 C/C++/CUDA 库的 8 题放在库存 [`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)，不列入主基准）。

- **参考来源**：直接取自权威开源仓库自带的纯 PyTorch 代码（如 `neuraloperator`、`TorchPhysics`、`torch-harmonics`、`OpenFold`、`MACE`、`deepwave` 等），去掉第三方依赖，记录对应仓库与 Commit 版本号。目前已有 **48 / 82 题**完成上游真实 `.py` 源码逐行抽离，并用 `provenance.yaml` 验证了和上游代码在 FP64 下 1:1 一致（中位误差 `1.87e-16`）。
- **测精度（跑在 CPU，FP64）**：与华为 `CANN Bench` 默认策略（`fp64_cpu`）一致，把输入升到 **FP64 在 CPU 上现场算出标准答案**，再和昇腾 NPU 上待测算子的输出比误差——避免参考代码自身在低精度 NPU 上溢出算歪，同时支持隐藏测例和防作弊随机输入现场重算。误差判定严格对齐 `CANN Bench` §4.4 的三分区规则（常规值区、小值区、相消区；必要时触发 NPU/CPU 同精度三方比值），并在昇腾 910B3 上默认关闭 HF32 避免假性误差。目前本机 CPU 已跑完 **82 / 82 题（1,752 / 1,752 测例）**全部通过，详见 [`cpu_precision_and_alignment_audit.md`](./cpu_precision_and_alignment_audit.md)。
- **测性能（跑在昇腾 NPU，原精度）**：把同一份 PyTorch 代码放到 **昇腾 NPU 上用原精度（`FP32 / BF16 / FP16`）** 跑出耗时作为速度基线（有 CANN 官方算子时同步对比官方算子），不和 CPU 比快慢，并结合硬件理论速度上限（HAP）评分。支持用 [`export_cann_bench_suite.py`](../scripts/export_cann_bench_suite.py) 一键导出为标准 `CANN Bench` 目录，已验证可被 SEAM **82 / 82 题**直接加载。
- **AI4Sci 专属防作弊红线**：底层 FFT 题禁止直接透传调用 `torch.fft` / `aclnnFft`（仅作速度基线）；PINN 微分题借鉴 `SciKernelBench` 做诚实度检查，禁止回退 `torch.autograd.grad` 偷懒。

---

# 四、补充资料（按需查阅）

| 类别 | 文件 | 说明 |
| :--- | :--- | :--- |
| **网页与汇报** | [`docs/index.html`](./index.html) / [在线网页](https://mastersummer.github.io/ascend-sci-kernel/) | 82 道主线算子交互式筛选浏览器 |
| | [`ask_operator_selection_slides.html`](./ask_operator_selection_slides.html) | 14 页离线/在线 HTML PPT（介绍两版选型演进与权威背书） |
| **权威性与数据背书** | [`operator_importance_endorsement.md`](./operator_importance_endorsement.md) | 443 次跨库复现统计、Top-25 支柱算子榜、57/82 大厂手写核明细 |
| | [`authority_quant_summary.md`](./authority_quant_summary.md) | 筛选漏斗、论文引用与 PyPI 下载量汇总表 |
| | [`live_usage_audit_32_repos.md`](./live_usage_audit_32_repos.md) | 32 个锁 SHA 上游仓库实时验活原始快照 |
| | [`operator_domains_and_works.md`](./operator_domains_and_works.md) | 各算子对应应用领域与顶刊/知名代表工作 |
| **精度与评测细节** | [`cpu_precision_and_alignment_audit.md`](./cpu_precision_and_alignment_audit.md) | 82 题本机 CPU 精度审计与 48 题上游 1:1 误差表 |
| | [`evaluation_guidelines.md`](./evaluation_guidelines.md) | 评测流程、指标设计与防作弊建议 |
| | [`tasks/README.md`](../tasks/README.md) / [`CONTRIBUTING.md`](../CONTRIBUTING.md) | 单题目录规范、昇腾 910B3 运行命令与新题提交流程 |
| **设计与清单归档** | [`design_report_v2.md`](./design_report_v2.md) / [`v1_pipeline_stage1_models.md`](./v1_pipeline_stage1_models.md) | 竞品调研、准入标准与 `v1.0/v1.1` 上游仓库筛选记录 |
| | [`flagship_m1_fft.md`](./flagship_m1_fft.md) / [`flagship_m2_pinn.md`](./flagship_m2_pinn.md) / [`taxonomy_v2.md`](./taxonomy_v2.md) | M1 FFT、M2 PINN 双旗舰专题拆解与分类说明 |
| | [`catalog/operators_v2.csv`](../catalog/operators_v2.csv) / [`upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml) | 87 道主基准总表与 32 个锁定 SHA 的上游仓库清单 |
