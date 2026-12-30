# ASK v1.1 建设路线（业界四步流水线）：第一步——真实生产模型与高影响力开源库遴选标准

> **基线冻结**：原 69 题（64 题已落地 `Core_NPU_Native` + 5 题 FP64 拓展）已打标冻结为 **`v0.1`**（git tag `v0.1` @ `a6c01f5`）。  
> **v1.1 目标**：从 `v0.1` 的“按论文数学公式手写教科书 Golden”全面升级为 **业界四步流水线（Model Selection → End-to-End Profiling & Hook → Source-Grounded Golden + 1:1 数值对拍 → End-to-End 回插验证）**，目前已完成 **32 个主流 AI4Sci 开源仓库**的定量遴选与 Commit SHA 锁定，共支撑 **82 道昇腾原生主线算子**。

---

## 一、四步流水线总览（v0.1 → v1.1 → 真机闭环）

| 阶段 | 核心产出 | 验收红线 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **Step 1：真实模型与开源库遴选** | [`catalog/upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml) + [`scripts/fetch_upstream_sources.py`](../scripts/fetch_upstream_sources.py) + [`scripts/audit_upstream_usage.py`](../scripts/audit_upstream_usage.py) | 全部通过 4 条技术硬门槛 + 四维真实使用度分级，锁定公开 GitHub 仓库与 **40 位 Commit SHA** | **已完成（32 个仓库）** |
| **Step 2：端到端 Profiling 与 Hook 抓包** | 代表模型前向+反向 `torch.profiler` 热点占比报告 + 真实 `input_shape`/`dtype`/`value_range`/`attrs` 抓包表 | 证明入选算子确为真实模型 Top-K 热点，并反哺测例真实尺寸配置 | **待真机补齐** |
| **Step 3：源码级抽离 + 1:1 对拍** | 逐行从锁定 Commit 的真实 `.py` 抽离零依赖 `golden.py` + `provenance.yaml` | 抽离版 `golden.py` 与上游真实模块对同一随机输入误差 `< 1e-6`（FP32）/ `< 1e-12`（FP64） | **已完成 48 / 82 题**（中位误差 `1.87e-16`） |
| **Step 4：昇腾真机实测与端到端回插** | 昇腾 NPU 全量 82 题原精度基线 + SEAM / 多 Agent 评测 + 生成核回插原模型验证端到端加速 | 消除“沙盒假加速”，产出可复现榜单与失败剖析 | **下一步进行**（SEAM 82/82 接口已打通） |

---

## 二、仓库是怎么选的？两条来源线 + 两层筛选标准

### 1. 两条来源线（避免偏科）
- **第一线（18 个）：五大数学范式的“顶刊旗舰模型 + 大厂事实标准库”**  
  按 `M1`–`M5` 每条线优先锁定领域公认标杆（如 `neuraloperator`、`NVIDIA/torch-harmonics`、`FourCastNet`、`microsoft/aurora`、`TorchPhysics`、`folx`、`torchdiffeq`、`e3nn`、`MACE`、`FAIRChem`、`OpenFold`、`Boltz`、`ProteinMPNN`、`Transolver` 等）。
- **第二线（14 个）：各学科一线真正在用的“可微物理 / 专业工具库”**  
  避免只看热门大模型而漏掉科研日常高频算子，补齐各细分领域公认的一线 PyTorch 工具库（如地震波 `deepwave`、MRI/CT `torchkbnufft`/`deepinv`、3D 医学分割 `nnU-Net`、单细胞 `scvi-tools`、最优传输 `geomloss`、物理求解/SDE `deepxde`/`pykan`/`torchsde`、分子力场 `torchani`/`tad-dftd3`/`egnn`、李群 `pypose`、基因组 `enformer`）。

### 2. 第一层：4 条必过技术硬门槛（一票否决）
每个入选仓库必须同时满足以下 4 条硬约束：
1. **源码公开且可锁定版本**：GitHub 公开仓库，必须可锁定 **40 位 Git Commit SHA** 与具体 `.py` 源文件路径，保证随时可复现、可溯源。
2. **具备纯 PyTorch 参考路径**：核心计算不能全封死在闭源二进制或纯 C++/CUDA/Fortran 库里，确保 100% 兼容华为 `CANN Bench` 的 CPU FP64 在线评测（仅含 C/C++/CUDA 库的 8 道算子单独归档至库存 [`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)，不混入主基准）。
3. **能抽出非通用 DL 的独立科学算子**：至少贡献去重后独有的科学计算算子；若一个科学仓库底层本质上全在跑常规 `Conv2D / MatMul / LayerNorm / Standard Attention`（与 `CANN Bench` 重合），不会为了凑仓库数硬拉进来。
4. **领域与范式配额平衡**：覆盖 `M1`（FFT/谱）、`M2`（PINN/高阶微分）、`M3`（等变张量）、`M4`（科学高维注意力）、`M5`（网格/粒子/稀疏）五大昇腾原生主线与主流科学学科。

### 3. 第二层：真实使用度量化分级标准（反“唯 Star 论”，脚本全自动判定）
为避免被“高 Star 玩具库”误导，同时不漏掉低 Star 但真实高频在用的硬核工具库，我们在 [`scripts/audit_upstream_usage.py`](../scripts/audit_upstream_usage.py) 中固化了实时验活标准，联网拉取 **GitHub API + PyPI Stats（不含镜像的近 30 天下载）+ OpenAlex（精确论文引用）** 并按以下固定阈值分级：

| 分级 | 量化判定公式（满足任意一条即可） | 准入含义 | 当前 32 仓分布 |
| :--- | :--- | :--- | :---: |
| **`T1_HighUsage`** | • PyPI 近 30 天下载 **≥ 10,000**<br>• 或（PyPI 30 天 **≥ 3,000** 且 Issue/PR **≥ 150**）<br>• 或 OpenAlex 论文引用 **≥ 3,000**<br>• 或（GitHub Star **≥ 2,000** 且年均引用 **≥ 400**） | 领域内事实标准、真实高频在用（**优先入选**） | **24 / 32（75.0%）** |
| **`T2_Active`** | • PyPI 近 30 天下载 **≥ 1,500**<br>• 或 OpenAlex 论文引用 **≥ 1,000**<br>• 或年均引用 **≥ 200**<br>• 或（Issue/PR **≥ 100** 且近 2 年有提交） | 顶刊代表工作或活跃专业工具库（**合格入选**） | **6 / 32（18.8%）** |
| **`T3_Niche`** | 未达上述门槛，但近 2 年内仍有维护或代表顶会关键新算子 | 仅做**极少量特例补齐缺口**（观察名单） | **2 / 32（6.2%）** |
| **`Stale_Check`** | 超过 24 个月无提交，且 PyPI `< 1,500` 且引用 `< 1,000` | **直接淘汰，不收入** | **0 / 32（0%）** |

**标准设计的两点核心考量**：
- **用“OR”组合兼顾学术经典与工程刚需**：
  - 没发 PyPI 包但学术极高引的仓库不会吃亏（如 `OpenFold` 论文引用 **53,333 次**）；
  - Star 不高但工业/科研每天都在装的硬核工具库也不会漏掉（如 `deepwave` 仅 396★ 但 PyPI 30 天下载 **30,803 次**；`tad-dftd3` 仅 28★ 但背后 DFT-D3 引用 **66,509 次**、30 天下载 **3,126 次**）；
  - 同领域对比时优先选真实安装与活跃维护更高的库（如单细胞领域选 PyPI 30 天 **52,828 次**、4,180 个 Issue/PR 的 `scvi-tools`）。
- **关于 2 个 `T3_Niche` 特例的透明说明**：
  - 32 个仓库中 **30 / 32（93.8%）** 硬过 `T1 / T2` 线，**0 个 `Stale_Check`**；
  - 仅有的 2 个 `T3` 特例是 `HazyResearch/flash-fft-conv`（ICLR 2024，超长基因组模型 Evo 2 的长卷积 FFT 核）和 `kuleshov-group/caduceus`（ICML 2024，反向互补等变 DNA 骨干），用于补齐超长基因组这一重要细分方向的算子缺口。

> 32 个仓库的完整实时验活原始快照见 [`live_usage_audit_32_repos.md`](./live_usage_audit_32_repos.md)，可随时运行 `python3 scripts/audit_upstream_usage.py --scope existing` 复现。

---

## 三、已锁定 Commit SHA 的 32 个权威上游模型与开源库（总计 69,884★）

完整机器可读配置见 [`catalog/upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml)，可通过 `python3 scripts/fetch_upstream_sources.py --out <dir>` 一键按精确 SHA 拉取全部 `.py` 源文件并生成 SHA256 清单。

| # | 模型 / 开源库 | GitHub 仓库 | Stars | 代表顶刊 / 机构 / 实测指标 | 锁定 SHA | 核心算子源文件 | 对应 ASK 算子 |
| :-: | :--- | :--- | --: | :--- | :---: | :--- | :--- |
| 1 | **Fourier Neural Operator (FNO 2D/3D)** | `neuraloperator/neuraloperator` | 4,046 | ICLR 2021 / JMLR 2024 | `a6648eeeb6` | `neuralop/layers/spectral_convolution.py` | `M1-L3-04`, `M1-L4-03`, `M1-L3-08`, `M5-L4-03` |
| 2 | **SFNO / FourCastNet v2 & DISCO** | `NVIDIA/torch-harmonics` | 737 | ICML 2023 / ICLR 2023 (NVIDIA) | `4a1c0165b8` | `torch_harmonics/sht.py`, `legendre.py` | `M1-L3-05`, `M1-L4-04`, `M1-L4-05`, `M4-L4-07` |
| 3 | **FourCastNet (AFNO-2D)** | `NVlabs/FourCastNet` | 710 | ICLR 2022 / NVIDIA Climate | `93360c1720` | `networks/afnonet.py` | `M1-L3-06` |
| 4 | **FlashFFTConv (Evo 2 / HyenaDNA)** | `HazyResearch/flash-fft-conv` | 362 | ICLR 2024 / Nature 2026 | `b877102871` | `flashfftconv/depthwise_1d.py`, `conv.py` | `M1-L4-01`, `M1-L3-02` |
| 5 | **Hyena Hierarchy** | `HazyResearch/safari` | 920 | ICML 2023 / NeurIPS 2023 | `02220c69d2` | `standalone_hyena.py` | `M4-L3-06` |
| 6 | **torch-pme (PME & Ewald)** | `lab-cosmo/torch-pme` | 84 | J. Chem. Phys. 2025 | `944cf70971` | `src/torchpme/calculators/{ewald,pme}.py` | `M1-L5-01`, `M5-L3-04` |
| 7 | **TorchPhysics (SciKernelBench 上游)** | `Qewton-Labs/torchphysics` | 472 | ICML 2026 AI4Physics | `fc22194196` | `differentialoperators.py` | `M2-L3-01..05`, `07`, `09..10`, `M2-L4-01` |
| 8 | **Forward Laplacian (folx)** | `microsoft/folx` | 112 | Nature MI 2024 | `f4ac05202d` | `folx/ad.py` | `M2-L5-01` |
| 9 | **Neural ODE (torchdiffeq)** | `rtqichen/torchdiffeq` | 6,519 | NeurIPS 2018 Best Paper | `657943acef` | `torchdiffeq/_impl/{adjoint,rk_common}.py` | `M2-L5-02` |
| 10 | **MACE** | `ACEsuit/mace` | 1,470 | NeurIPS 2022 / MACE-MP-0 | `79e484ac46` | `mace/modules/symmetric_contraction.py` | `M3-L4-03`, `M3-L5-01` |
| 11 | **e3nn** | `e3nn/e3nn` | 1,295 | 等变 GNN 生态底座 | `2aa7f58440` | `e3nn/o3/{_spherical_harmonics,_wigner}.py` | `M3-L2-01/02`, `M3-L3-02`, `M3-L4-01/02` |
| 12 | **Meta FAIRChem (UMA / eSCN)** | `facebookresearch/fairchem` | 2,406 | ICML 2023 / ICLR 2024 / UMA 2025 | `881a9a24c3` | `quaternion_wigner_utils.py`, `mole.py` | `M3-L4-04`, `M3-L2-02`, `M3-L4-05` |
| 13 | **OpenFold (AlphaFold 2)** | `aqlaboratory/openfold` | 3,468 | Nature 2021 / Nat. Meth. 2024 | `be2ec1841f` | `triangular_*.py`, `structure_module.py` | `M4-L4-01/02/03`, `M4-L3-02/04` |
| 14 | **Boltz-1 (AlphaFold 3 开源复现)** | `jwohlwend/boltz` | 4,401 | MIT / Nature 2024 复现 | `b1ebfc46ec` | `src/boltz/model/layers/pairformer.py` | `M4-L3-01/03`, `M4-L4-04` |
| 15 | **Transolver** | `thuml/Transolver` | 449 | ICML 2024 | `75e0f67643` | `Physics_Attention.py` | `M4-L3-05` |
| 16 | **Microsoft Aurora (Swin3D)** | `microsoft/aurora` | 1,060 | Nature 2023 / Nature 2025 | `52c7c1ef00` | `aurora/model/swin3d.py` | `M4-L4-05` |
| 17 | **ProteinMPNN** | `dauparas/ProteinMPNN` | 1,944 | Science 2022 | `8907e6671b` | `protein_mpnn_utils.py` | `M4-L2-01` |
| 18 | **Caduceus (DNA SSM)** | `kuleshov-group/caduceus` | 257 | ICML 2024 | `0060a6d807` | `caduceus/modeling_rcps.py` | `M4-L4-06` |
| 19 | **Deepwave (地震波仿真/FWI)** | `ar4/deepwave` | 396 | MIT（30.8k PyPI/30d） | `9b4e62cf80` | `src/deepwave/{scalar,_regular_grid}.py` | `M5-L3-06` |
| 20 | **TorchKbNufft (可微 NUFFT)** | `mmuckley/torchkbnufft` | 258 | ISMRM 2020（5.4k PyPI/30d） | `bda32abfeb` | `torchkbnufft/functional/nufft.py` | `M1-L4-02` |
| 21 | **DeepInverse (CT Radon/FBP)** | `deepinv/deepinv` | 873 | JMLR/JOSS 2024–2025（4.8k PyPI/30d） | `79efc850f3` | `deepinv/physics/tomography.py` | `M1-L3-10` |
| 22 | **DeepXDE / DeepONet** | `lululxvi/deepxde` | 4,541 | Nature MI 2021 / SIAM Review（7,684 cites） | `01a6e08795` | `deepxde/nn/pytorch/deeponet.py` | `M2-L3-12` |
| 23 | **KAN (pykan)** | `KindXiaoming/pykan` | 16,351 | ICLR 2025（5,270 cites） | `ecde4ec327` | `kan/{spline,KANLayer}.py` | `M2-L3-13` |
| 24 | **torchsde (可微 SDE)** | `google-research/torchsde` | 1,726 | AISTATS 2020（1.96M PyPI/30d） | `eb3a00e31c` | `torchsde/_core/methods/milstein.py` | `M2-L5-03` |
| 25 | **TorchANI (Behler-Parrinello AEV)** | `aiqm/torchani` | 568 | JCIM 2020（6.4k PyPI/30d） | `eaea59d002` | `torchani/aev/{_computer,_terms}.py` | `M3-L3-03` |
| 26 | **EGNN** | `vgsatorras/egnn` | 552 | ICML 2021（1,885 cites） | `e9ca6c0c3e` | `models/egnn_clean/egnn_clean.py` | `M3-L3-04` |
| 27 | **PyPose (李群 SO(3)/SE(3))** | `pypose/pypose` | 1,631 | CVPR 2023（10.0k PyPI/30d） | `00c174f01c` | `pypose/lietensor/{operation,basics}.py` | `M3-L3-05` |
| 28 | **Enformer (基因组长程注意力)** | `lucidrains/enformer-pytorch` | 577 | Nature Methods 2021（1,915 cites） | `29cd2529f3` | `enformer_pytorch/modeling_enformer.py` | `M4-L3-07` |
| 29 | **scvi-tools (单细胞 ZINB)** | `scverse/scvi-tools` | 1,746 | Nature Methods 2018（52.8k PyPI/30d） | `71fb046aa2` | `src/scvi/distributions/_negative_binomial.py` | `M5-L2-05` |
| 30 | **GeomLoss (Sinkhorn OT)** | `jeanfeydy/geomloss` | 719 | AISTATS 2019（29.4k PyPI/30d） | `00e493f36b` | `src/geomloss/_legacy/sinkhorn_samples.py` | `M5-L3-07` |
| 31 | **tad-dftd3 (可微 DFT-D3)** | `dftd3/tad-dftd3` | 28 | JCC 2011（66.5k cites / 3.1k PyPI/30d） | `d74ed3541f` | `src/tad_dftd3/disp.py`, `rational.py` | `M5-L2-02` |
| 32 | **nnU-Net v2 (3D 医学分割)** | `MIC-DKFZ/nnUNet` | 9,206 | Nature Methods 2021（15.2k cites / 234k PyPI/30d） | `f672540abf` | `nnUNetTrainer.py` | `M5-L3-08` |

> **注（通用数学原语类）**：`1D/2D/3D Mixed-Radix FFT`、`DCT/DST 泊松`、`STFT`、`3D 有限差分 Stencil`、`LBM D3Q19`、`Batch Tridiagonal`、`LJ/成键力`、`Segmented Scatter` 属于经典标准数值算法，其数学定义直接绑定 IEEE / PyTorch / OpenMM / PyG 标准实现。
