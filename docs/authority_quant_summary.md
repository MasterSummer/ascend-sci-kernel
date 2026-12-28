# `ascend-sci-kernel`（ASK）算子权威性量化背书报告

> **数据口径**：以下全部数据直接统计自仓库实盘文件 [`catalog/operators_v2.csv`](../catalog/operators_v2.csv)、[`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)、[`catalog/upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml) 及 `tasks/` 下全部 64 份 `cases.yaml` 与 30 份 `provenance.yaml`（对应 `main @ 38331bb`）。  
> **重要口径澄清**：表 4 中的“华为 MindScience 映射”指的是**该算子所服务的科学应用场景可归口到哪个华为科学套件（潜在需求面）**，而**并非**华为 CANN 已有对应的高性能算子实现（在官方 `CANN Bench Season 2` 的 60 道算子中，AI4Sci 覆盖为 0）。因此这组算子既能直接计算与对比昇腾 NPU 性能，也精准指向昇腾生态的新算子建设缺口。

---

## 一、算子筛选漏斗与总体规模（单位清晰分栏）

```text
250+ 条原始候选（竞品拆题 + 18 个大厂/开源定制算子库）
   │  ① 剔除 CANN Bench 通用 DL + 同质算子归并 + 尺寸变体收口进 cases.yaml
   ▼
  79 道（初筛独立 AI4Sci 算子）
   │  ② 移入库存 10 道：仅含 C/C++/CUDA 专属库、无纯 PyTorch 参考（不兼容 CANN Bench）
   ▼
  69 道（纯 PyTorch 主基准总库，catalog/operators_v2.csv）
   │  ③ 暂缓 5 道：强依赖 FP64 双精度，910B3 当前阶段标为拓展暂不做
   ▼
  64 道（昇腾原生主线已落地，Core_NPU_Native）
```

| 统计口径 | 指标 | 数值 | 单位 | 含义说明 |
| :--- | :--- | --: | :---: | :--- |
| **算子筛选** | 原始候选池 | 250+ | 条 | `SciKernelBench`(144) + `VitaKernels`(108) + 18 定制库初筛 |
| | 去重归并后独立算子 | 79 | 道 | 剔除通用 DL 与同算子尺寸拆题水分 |
| | 移入库存（纯 C/CUDA 库） | −10 | 道 | 占比 12.7%，归档于 `operators_backlog_non_pytorch.csv` |
| | 纯 PyTorch 主基准总库 | 69 | 道 | 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 规范 |
| | FP64 拓展暂缓 | −5 | 道 | 占比 7.2%，标为 `Extended_FP64_Deferred` |
| | **昇腾原生主线已落地** | **64** | **道** | 92.8%（占主基准），全部完成 5 件套并可实测性能 |
| **测例规模** | **总测例（Public + Hidden）** | **3,200** | **条** | `64 × (20 Public + 30 Hidden) = 1,280 + 1,920`；SEAM 加载 64/64 |
| **v1.0 源码升级** | **已完成源码 1:1 对齐** | **30 / 64** | **道** | **46.9%** 核心旗舰题，锁定 **18 个**权威仓库 40 位 SHA |

---

## 二、数学范式 × 难度分级（L1–L5）× 优先级 × 源码对齐交叉表

| 数学范式（`math_category`） | 主基准（道） | 昇腾主线（道） | FP64 拓展（道） | L1 / L2 / L3 / L4 / L5 | P0 / P1 / P2 | Batch1 友好 / Batch2 挑战 | v1.0 源码对齐（占主线比） |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`M1_Spectral_FFT`** ★旗舰 | 17 | 15 | 2 | 0 / 3 / 8 / 4 / 2 | 10 / 7 / 0 | 14 / 3 | **6**（40.0%） |
| **`M2_Autodiff_PDE_PINN`** ★旗舰 | 19 | 18 | 1 | 1 / 0 / 11 / 5 / 2 | 7 / 10 / 2 | 14 / 5 | **9**（50.0%） |
| **`M3_Equivariant_Tensor`** | 9 | 9 | 0 | 1 / 2 / 1 / 4 / 1 | 6 / 3 / 0 | 3 / 6 | **4**（44.4%） |
| **`M4_HighDim_SciAttention`** | 13 | 13 | 0 | 0 / 1 / 6 / 6 / 0 | 7 / 4 / 2 | 13 / 0 | **9**（69.2%） |
| **`M5_Mesh_Particle_Sparse`** | 10 | 9 | 1 | 2 / 3 / 4 / 1 / 0 | 4 / 4 / 2 | 6 / 4 | **2**（22.2%） |
| **`M6_SciLinAlg_Quantum`** | 1 | 0 | 1 | 0 / 0 / 1 / 0 / 0 | 1 / 0 / 0 | 0 / 1 | 0（—） |
| **合计** | **69** | **64** | **5** | **4 / 9 / 31 / 20 / 5** | **35 / 28 / 6** | **50 / 19** | **30（46.9%）** |

> 难度结构对标：L3–L4 占 **73.9%**（51/69），L5 占 **5 道**，与华为官方 `CANN Bench Season 2`（`2 / 13 / 27 / 13 / 5`）高度同构。

---

## 三、学术权威背书量化表（顶刊 / 顶会覆盖）

| 学术背书类别 | 主基准 69 道覆盖 | 占比 | 昇腾主线 64 道覆盖 | 占比 | 代表工作举例 |
| :--- | --: | --: | --: | --: | :--- |
| ***Nature* 正刊** | 11 | 15.9% | 11 | 17.2% | AlphaFold 2/3（2024 诺奖）、盘古气象、Aurora、RFdiffusion、Evo 2 |
| ***Nature* 顶级子刊**（*Nat. Methods / MI / Comms*） | 4 | 5.8% | 4 | 6.2% | OpenFold、Forward Laplacian (`folx`)、NequIP、CACE-LES |
| ***Science* 正刊** | 4 | 5.8% | 4 | 6.2% | GraphCast、ProteinMPNN、Hidden Fluid Mechanics |
| ***Nature* / *Science* 系列去重合计** | **17** | **24.6%** | **17** | **26.6%** | 主线超 **1/4** 直接源自 *Nature* / *Science* |
| **AI 顶会（ICML / NeurIPS / ICLR）** | 18 / 8 / 16 | — | 18 / 8 / 15 | — | FNO、SFNO、AFNO、MACE、Transolver、EquiformerV2、Neural ODE |
| **超算 / 物理计算顶刊（SC / JCP / SIAM 等）** | 18 | 26.1% | 15 | 23.4% | TurboFNO (SC'25)、PINNs (JCP'19)、torch-pme (JCP'25)、DeepXDE |
| **明确绑定同行评审顶刊/顶会去重合计** | **55 / 69** | **79.7%** | **52 / 64** | **81.2%** | — |
| **其余经典数值 / 大厂工业标准库** | **14 / 69** | **20.3%** | **12 / 64** | **18.8%** | `cuFFT` / `CANN ops-fft` / `cuEquivariance` / `PhysicsNeMo` / `OpenMM` / `MindSPONGE` |
| **总权威背书率（顶刊 ∪ 大厂标准库）** | **69 / 69** | **100.0%** | **64 / 64** | **100.0%** | 零无依据“拍脑袋”算子 |

---

## 四、产业大厂共识与业务需求面映射表

| 机构 / 生态维度 | 主基准 69 道覆盖 | 占比 | 昇腾主线 64 道覆盖 | 占比 | 口径说明与核心对应库 |
| :--- | --: | --: | --: | --: | :--- |
| **NVIDIA CUDA-X / AI4Sci 定制库** | **30 / 69** | **43.5%** | **28 / 64** | **43.8%** | 已有 NVIDIA 官方手写核：`cuEquivariance`、`torch-harmonics`、`PhysicsNeMo`、`Warp`、`FourCastNet`、`cuFFT` |
| **工业/开源标准科学计算库** | **19 / 69** | **27.5%** | **19 / 64** | **29.7%** | `e3nn`、`OpenMM`、`TorchPhysics`、`PyG/torch-scatter`、`torch-pme` |
| **Google DeepMind / OpenFold** | **12 / 69** | **17.4%** | **11 / 64** | **17.2%** | AlphaFold 2/3、GraphCast、MeshGraphNets、FermiNet |
| **Meta AI（FAIRChem）** | **5 / 69** | **7.2%** | **5 / 64** | **7.8%** | EquiformerV2、eSCN、UMA |
| **Microsoft Research** | **4 / 69** | **5.8%** | **3 / 64** | **4.7%** | Aurora、DeepSpeed4Science、`folx` |
| **潜在服务华为业务域（需求面，非已有核）** | **67 / 69** | **97.1%** | **62 / 64** | **96.9%** | `MindFlow`(27)、`MindSPONGE`(21)、`MindChemistry`(14)、`MindEarth`(13)、`ops-fft`(8)、`MindElec`(8) |

---

## 五、v1.0 锁 SHA 仓库影响力与 1:1 源码对拍精度表

| 维度 | 统计指标 | 实测数值 | 说明 |
| :--- | :--- | --: | :--- |
| **18 个锁 SHA 权威仓库** | 累计 GitHub Stars | **30,712★** | 均值 **1,706.2★** · 中位数 **990★** · 最高 **6,519★**（`torchdiffeq`） |
| | $\ge 1{,}000\text{★}$ / $\ge 500\text{★}$ 仓库数 | **9 / 12**（共 18） | 分别占比 **50.0%** / **66.7%** |
| | 宽松开源许可证合规率 | **18 / 18（100.0%）** | `MIT`(10)、`Apache-2.0`(5)、`BSD-3-Clause`(3) |
| **30 道旗舰题源码 1:1 对拍** | 严格位一致（误差 `= 0.0`） | **14 / 30（46.7%）** | 与锁定 SHA 上游真实 `.py` 逐比特一致 |
| | FP64 机器精度级（$\le 10^{-15}$） | **24 / 30（80.0%）** | 仅浮点结合律尾差 |
| | 中位误差 / 最大误差 | **`1.04e-16` / `2.76e-12`** | **30 / 30（100%）** 满足 `< 1e-10` 红线 |

---

## 六、计算特征与求导复杂度量化表（昇腾主线 64 道）

| 维度 | 子类 | 算子数（道） | 占比 | 差异化价值 |
| :--- | :--- | --: | --: | :--- |
| **硬件瓶颈模式** | `Hybrid_Cube_Vector` | 30 | 46.9% | 直击昇腾 Cube + Vector 融合流水核心优化空间 |
| | `Vector_Bound` | 11 | 17.2% | 覆盖纯 Vector Core 蝶形 / 激活 / 物理公式 |
| | `Irregular_Sparse` | 9 | 14.1% | 检验非结构化网格、CSR 聚合与稀疏等变 |
| | `Memory_Bound` / `Cube_Bound` / `Launch_Bound` | 6 / 6 / 2 | 21.9% | 覆盖显存带宽墙、稠密算力墙与小核启动延迟 |
| **求导与训练覆盖** | `Fwd_Bwd`（前向 + 反向训练） | 44 | 68.8% | 覆盖训练与保守力反向求导 |
| | `2nd_Order_Autodiff`（二阶高阶导） | 17 | 26.6% | 直击 `torch.compile` double backward 断层 |
| | `Implicit_Adjoint`（隐式伴随法） | 1 | 1.6% | Neural ODE 连续伴随反向 |
| | `Forward_Only`（仅前向） | 2 | 3.1% | **96.9%（62/64）含反向/高阶导**，显著超越仅推理基准 |

---

## 七、防“刷 Star 玩具库”：四维真实使用度验活（OpenAlex 实测引用 × PyPI 近 30 天下载）

为了证明入选仓库不是“发完论文就无人问津的演示代码”，本项目建立可一键复现的自动化验活脚本 [`scripts/audit_upstream_usage.py`](../scripts/audit_upstream_usage.py)，实时拉取 **GitHub 活跃度（Stars / 累计 Issue&PR / 最近提交）× PyPI 近 30 天真实下载量（去镜像）× OpenAlex 实测学术引用**。

### 7.1 四条客观准入硬阈值
1. **学术总引用**：OpenAlex 实测总引用 **$\ge 1{,}000$ 次**（或近 2 年爆发模型年均引用 **$\ge 300\text{ 次/年}$**）；
2. **持续生命力**：年均引用 **$\ge 200\text{ 次/年}$**，拒绝过气算法；
3. **真实装机使用（反水分）**：PyPI 近 30 天真实下载 **$\ge 3{,}000$ 次**（T1 高频刚需 $\ge 10{,}000$ 次），或大厂闭环框架深度集成；
4. **活跃社区互动**：累计 Issue/PR **$\ge 100$ 条**且持续维护，杜绝“高 Star 零用户”仓库。

### 7.2 ASK 已收录 12 大核心经典模型实测学术引用 & 真实 PyPI 下载（对照组）

> 仅以下 12 篇代表作的 OpenAlex 实时累计引用已达 **152,664 次**；对应核心 PyPI 包近 30 天合计真实下载超 **200 万次**。

| ASK 已收录模型 | 发表年份 / 顶刊 | OpenAlex 总引用 | 年均引用 | 对应 PyPI 包近 30 天下载 |
| :--- | :--- | --: | --: | --: |
| **AlphaFold 2** | 2021 *Nature*（2024 诺奖） | **53,333** | 10,667 | *(OpenFold/Conda 源码)* |
| **PINNs** | 2018/19 *JCP* | **31,419** | 3,927 | `deepxde`: 7,752 |
| **AlphaFold 3 / Boltz** | 2024 *Nature* | **21,409** | 10,704 | `boltz`: **31,526** |
| **Neural ODE (`torchdiffeq`)** | 2018 *NeurIPS* (Best Paper) | **9,052** | 1,132 | `torchdiffeq`: **968,209** |
| **FNO (`neuraloperator`)** | 2021 *ICLR* | **7,534** | 1,507 | `neuraloperator`: **10,081** |
| **SIREN** | 2020 *NeurIPS* | **5,010** | 835 | *(标准架构)* |
| **GraphCast** | 2023 *Science* | **3,749** | 1,250 | *(DeepMind 源码)* |
| **NequIP / `e3nn`** | 2022 *Nat. Comms* | **3,503** | 876 | `e3nn`: **651,574** |
| **盘古气象 / Aurora** | 2023 / 2025 *Nature* | **3,341** | 1,114 | `microsoft-aurora`: **8,575** |
| **ProteinMPNN** | 2022 *Science* | **3,141** | 785 | *(源码分发)* |
| **MACE (`mace-torch`)** | 2022 *NeurIPS* | **2,095** | 524 | `mace-torch`: **175,207** |
| **SFNO (`torch-harmonics`)** / **FAIRChem** | 2023 *ICML* / 2024 *ICLR* | — | — | **82,651** / **65,303** |

---

## 八、v1.1 扩题路线图：通过四维验活的新增候选库（去华为同质化 + 填补前沿空白）

机器可读候选注册表已沉淀至 [`catalog/expansion_candidates_v1_1.yaml`](../catalog/expansion_candidates_v1_1.yaml)，分三条高辨识度扩展线，全部经 `audit_upstream_usage.py` 实时验活：

| 扩展线 | 精选验活库 / 经典模型 | PyPI 近 30 天下载 | OpenAlex 引用 | 累计 Issue/PR | 拟新增核心缺口算子 |
| :--- | :--- | --: | --: | --: | :--- |
| **A. 类 Deepwave 可微物理库** | **`torch-sim`** (`TorchSim/torch-sim`) | **40,623** | — | **704** | 批量 PBC FIRE 弛豫与分子积分核 |
| | **`deepwave`** (`ar4/deepwave`，自带 `python_backend` + `.cu`) | **30,803** | — | 139 | 高阶声波 FDTD+PML、交错网格弹性波 FWI |
| | **`geomloss`** (`jeanfeydy/geomloss`) | **29,373** | — | 102 | 对数域 Sinkhorn 最优传输（单细胞/物理） |
| | **`pykeops`** (`getkeops/keops`) | **16,346** | — | **456** | 零显存膨胀 $O(N^2)$ N-Body 核缩并 |
| | **`pypose`** (`pypose/pypose`) | **9,972** | — | **560** | $SO(3)/SE(3)$ 李群指数/对数映射与雅可比 |
| | **`torchani`** (`aiqm/torchani`，自带 `cuaev` + 纯 Torch) | **6,440** | — | **723** | Behler-Parrinello 径向+角向 AEV 对称函数 |
| | **`torchkbnufft`** / **`deepinv`** | **5,438** / **4,757** | — | 106 / **1,554** | 纯 PyTorch Kaiser-Bessel NUFFT & CT 可微 FBP |
| | **`tad-dftd3`** / **`PhiFlow`** / **`torchsde`** | **3,126** / **3,090** / **1.96M** | — | 124 / 225 / 162 | 纯 PyTorch DFT-D3 色散、半拉格朗日平流、SDE 伴随 |
| **B. S/A 级缺失经典里程碑** | **`nnU-Net`** (`nnunetv2`) | **234,189** | **15,232** | — | 3D 分组转置卷积（同步命中 `Ascend#52,#85`） |
| | **`scVI`** (`scvi-tools`) | **52,828** | **3,231** | — | 单细胞 ZINB 零膨胀负二项似然与梯度核 |
| | **`DeepONet`** (`deepxde`) | **7,752** | **7,684** | — | Branch–Trunk 多输出算子缩并 + 物理求导 |
| | **`KAN`** (`pykan`) | **8,374** | **5,270** | — | 批量 B-Spline 样条基求值与缩并（融合加速 5–10×） |
| | **`RFdiffusion`** / **`DeePMD-kit v3`** / **`Enformer`** / **`EGNN`** | — | **1,885 ~ 3,835** | — | $SE(3)$ 李群扩散、`se_e2_a`、200kb DNA 基函数注意力、EGNN |
| **C. 真实 GitHub Issue 缺口** | `Ascend/pytorch#194`, `fairchem#2305`, `physicsnemo#2456`, `torch-harmonics#377`, `neuraloperator#726` | — | — | 均为实锤 Issue | 昇腾 STFT/ISTFT、UMA MOLE 融合专家、GeoTransolver 精确 kNN、球面 S2 邻域注意力、分块 GNO 核积分 |

> 一键复现最新验活数据：`python3 scripts/audit_upstream_usage.py --scope all --out-md /tmp/ask_live_audit.md`

