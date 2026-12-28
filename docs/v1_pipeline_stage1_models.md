# ASK v1.0 建设路线（业界四步流水线）：第一步——真实生产模型与高影响力开源库遴选

> **基线冻结**：原 69 题（64 题已落地 `Core_NPU_Native` + 5 题 FP64 拓展）已打标冻结为 **`v0.1`**（git tag `v0.1` @ `a6c01f5`）。  
> **v1.0 目标**：从 v0.1 的“按论文数学公式手写教科书 Golden”全面升级为 **业界四步流水线（Model Selection → End-to-End Profiling & Hook → Source-Grounded Golden + 1:1 数值对拍 → End-to-End 回插验证）**。

---

## 一、四步流水线总览（v0.1 → v1.0）

| 阶段 | 核心产出 | 验收红线 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **Step 1：真实模型与开源库遴选** | [`catalog/upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml) + [`scripts/fetch_upstream_sources.py`](../scripts/fetch_upstream_sources.py) | 全部锁定公开 GitHub 仓库、Stars、顶刊出处、协议与 **40 位 Commit SHA** | **已完成（18 个仓库）** |
| **Step 2：端到端 Profiling 与 Hook 抓包** | 各模型前向+反向 `torch.profiler` 热点占比报告 + 真实 `input_shape`/`dtype`/`value_range`/`attrs` 抓包表 | 证明入选算子确为真实模型 Top-K 热点，且 Public Cases 标注真实模型配置来源 | 即将执行 |
| **Step 3：源码级抽离 + 1:1 对拍** | 逐行从锁定 Commit 的真实 `.py` 抽离零依赖 `golden.py` + `provenance.yaml` | 抽离版 `golden.py` 与上游真实模块对同一随机输入误差 `< 1e-6`（FP32）/ `< 1e-12`（FP64） | **首批旗舰算子启动中** |
| **Step 4：端到端回插与 910B3 实测** | SEAM 生成 Ascend C 算子回插原模型验证端到端加速 + 910B3 完整基线 `910b3.json` | 消除“沙盒假加速”，产出可复现榜单与失败剖析 | 排期中 |

---

## 二、Step 1 遴选硬指标（避免拍脑袋凑数）

每个入选的开源模型/算子库必须同时满足以下 4 条量化门槛：
1. **顶刊/顶会或大厂事实标准**：发表于 *Nature / Science / Nature Methods / Nature Machine Intelligence / ICML / NeurIPS / ICLR / SC / JCP*，或由 NVIDIA / Meta / Microsoft / 华为官方维护并被社区广泛采用；
2. **源码公开且具备纯 PyTorch 执行路径**：能够在无专有 CUDA 闭源二进制的前提下，直接锁定 Commit SHA 拉取 `.py` 源码并 100% 兼容华为 `CANN Bench` 在线 `golden.py`；
3. **跨学科与硬件范式覆盖均衡**：覆盖 `M1`（FFT/谱）、`M2`（PINN/微分）、`M3`（等变张量）、`M4`（科学高维注意力）、`M5`（粒子/网格/稀疏）全部五大昇腾原生主线；
4. **可复现单卡 Profiling**：支持用脚本独立实例化核心层/模型，采集真实热点耗时占比与运行时张量形态。

---

## 三、已锁定 Commit SHA 的 18 个权威上游模型与开源库

完整机器可读配置见 [`catalog/upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml)，可通过 `python3 scripts/fetch_upstream_sources.py --out <dir>` 一键按精确 SHA 拉取全部 `.py` 源文件并生成 SHA256 清单。

| # | 模型 / 开源库 | GitHub 仓库 | Stars | 代表顶刊 / 机构 | 锁定 Commit SHA | 核心算子源文件 | 对应 ASK 算子 |
| :-: | :--- | :--- | --: | :--- | :--- | :--- | :--- |
| 1 | **FNO 2D/3D** | `neuraloperator/neuraloperator` | 4,046 | ICLR 2021 / JMLR 2024 | `a6648eeeb6` | `neuralop/layers/spectral_convolution.py` | `M1-L3-04`, `M1-L4-03`, `M1-L3-08` |
| 2 | **SFNO / DISCO** | `NVIDIA/torch-harmonics` | 737 | ICML 2023 / ICLR 2023 | `4a1c0165b8` | `torch_harmonics/sht.py`, `disco/convolution.py` | `M1-L3-05`, `M1-L4-04`, `M1-L4-05` |
| 3 | **FourCastNet (AFNO)** | `NVlabs/FourCastNet` | 710 | ICLR 2022 (NVIDIA) | `93360c1720` | `networks/afnonet.py` | `M1-L3-06` |
| 4 | **FlashFFTConv** | `HazyResearch/flash-fft-conv` | 362 | ICLR 2024 / Evo 2 | `b877102871` | `flashfftconv/depthwise_1d.py`, `conv.py` | `M1-L4-01`, `M1-L3-02` |
| 5 | **Hyena Hierarchy** | `HazyResearch/safari` | 920 | ICML 2023 / NeurIPS 2023 | `02220c69d2` | `standalone_hyena.py` | `M4-L3-06` |
| 6 | **torch-pme** | `lab-cosmo/torch-pme` | 84 | J. Chem. Phys. 2025 | `944cf70971` | `src/torchpme/calculators/{pme,ewald}.py` | `M1-L5-01`, `M5-L3-04` |
| 7 | **TorchPhysics** | `Qewton-Labs/torchphysics` | 472 | SciKernelBench 上游 | `fc22194196` | `src/torchphysics/utils/differentialoperators/differentialoperators.py` | `M2-L3-01..10`, `M2-L4-01` |
| 8 | **Forward Laplacian** | `microsoft/folx` | 112 | Nature MI 2024 | `f4ac05202d` | `folx/ad.py` | `M2-L5-01` |
| 9 | **Neural ODE** | `rtqichen/torchdiffeq` | 6,519 | NeurIPS 2018 Best Paper | `657943acef` | `torchdiffeq/_impl/{adjoint,rk_common}.py` | `M2-L5-02` |
| 10 | **MACE** | `ACEsuit/mace` | 1,470 | NeurIPS 2022 / MACE-MP-0 | `79e484ac46` | `mace/modules/symmetric_contraction.py` | `M3-L4-03`, `M3-L5-01` |
| 11 | **e3nn** | `e3nn/e3nn` | 1,295 | 等变 GNN 生态底座 | `2aa7f58440` | `e3nn/o3/{_spherical_harmonics,_wigner,_linear}.py` | `M3-L2-01`, `M3-L2-02`, `M3-L3-02`, `M3-L4-01/02` |
| 12 | **FAIRChem / UMA** | `facebookresearch/fairchem` | 2,406 | ICML 2023 / ICLR 2024 | `881a9a24c3` | `.../quaternion/quaternion_wigner_utils.py` | `M3-L4-04`, `M3-L2-02` |
| 13 | **OpenFold (AF2)** | `aqlaboratory/openfold` | 3,468 | Nature 2021 / Nat. Meth. 2024 | `be2ec1841f` | `openfold/model/{triangular_*,outer_product_mean,structure_module}.py` | `M4-L4-01/02/03`, `M4-L3-02/04` |
| 14 | **Boltz-1 (AF3)** | `jwohlwend/boltz` | 4,401 | MIT / Nature 2024 复现 | `b1ebfc46ec` | `src/boltz/model/layers/pairformer.py` | `M4-L3-01/03`, `M4-L4-04` |
| 15 | **Transolver** | `thuml/Transolver` | 449 | ICML 2024 | `75e0f67643` | `Physics_Attention.py` | `M4-L3-05` |
| 16 | **Aurora (Swin3D)** | `microsoft/aurora` | 1,060 | Nature 2025 / Pangu 2023 | `52c7c1ef00` | `aurora/model/swin3d.py` | `M4-L4-05` |
| 17 | **ProteinMPNN** | `dauparas/ProteinMPNN` | 1,944 | Science 2022 | `8907e6671b` | `protein_mpnn_utils.py` | `M4-L2-01` |
| 18 | **Caduceus** | `kuleshov-group/caduceus` | 257 | ICML 2024 | `0060a6d807` | `caduceus/modeling_rcps.py` | `M4-L4-06` |

> **注（通用数学原语类）**：`1D/2D/3D Mixed-Radix FFT`、`DCT/DST 泊松`、`3D 有限差分 Stencil`、`LBM D3Q19`、`Batch Tridiagonal`、`LJ/成键力`、`Segmented Scatter` 属于经典标准数值算法，其数学定义直接绑定 IEEE/PyTorch/OpenMM/PyG 标准实现。
