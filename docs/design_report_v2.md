# `ascend-sci-kernel`（ASK）设计总报告：算子遴选标准、来源查重、分类体系与金标准方案

> **版本**：v2.1（对应主基准总库 [`catalog/operators_v2.csv`](../catalog/operators_v2.csv)，**69 个纯 PyTorch 上游标准算子**：64 个 `Core_NPU_Native` 主线 + 5 个 `Extended_FP64_Deferred` 拓展暂缓；另 10 个仅含 C/C++/CUDA 库算子移入库存 [`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)，不列入主基准）  
> **仓库地址**：https://github.com/MasterSummer/ascend-sci-kernel  
> **目标定位**：面向 **AI for Science (AI4Sci)** 的跨硬件（NVIDIA CUDA/Triton & 华为昇腾 AscendC/Triton-Ascend）底层算子评测基准；体系设计与难度分级深度对齐 **华为官方 `CANN Bench`**，服务 **MindScience** 科学计算场景，并优先支撑端侧算子生成 Agent（如 `seam`）的迭代实测。

---

## 一、背景与竞品定位：为什么构建 `ascend-sci-kernel`（ASK）？

### 1.1 现有 GPU / NPU KernelBench 全景对比

| Benchmark | 来源 / 发表状态 | 覆盖范围与规模 | 核心局限与本项目差异化 |
| :--- | :--- | :--- | :--- |
| **华为 `CANN Bench`** (`cann/cann-bench`) | 华为 CANN 官方（`arXiv:2607.20518`，Season 2） | 60 算子（L1–L5: `2/13/27/13/5`），**全为通用 DL/LLM/CV**（`Exp`, `SwiGLU`, `Conv2D`, `Matmul`, `SelectiveScan`, `KimiDeltaAttention` 等） | **AI4Sci 覆盖为 0**。其 Spec+Golden+`cases.yaml`（Public/Hidden）+ HAP 硬件锚定评分架构极具工业规范性，适合作为本项目的**主对齐目标与未来合入入口**。 |
| **`NPUKernelBench`** (`AscendKernelGen`) | 华为+鹏城+中大（`arXiv:2601.07160`） | L1–L3 基础/常见 DL 算子，强绑 MSOPGEN + AscendC C++ 填空模板 | 与昇腾 C++ 模板强耦合，难以跨 CUDA/Triton/Ascend 复用；我们**仅吸收其 `api_desc.md` 数学说明文档习惯**，不绑其模板。 |
| **`SciKernelBench`** | ICML 2026 **AI4Physics Workshop**（OpenReview，原仓库暂未完全公开） | 144 题（源自 `TorchPhysics`：L1 84 个微分原语 + L2 60 个 PDE 残差） | **仅覆盖 PINN 单一子域**，且大量题量为同一算子按维度/小中大尺寸展开；仅测前向残差。但提出的 **`Raw-Solved` vs `Honest-Solved` 静态诚实度审计**极具参考价值。 |
| **`VitaKernels`** | 预印本（`arXiv:2612.22237`，2026.12） | 108 题（源自 54 个生命科学模型：36 原子 + 72 模块），仅测推理 | **仅覆盖生命科学单一垂直领域**，不覆盖物理/气象/材料/流体/基础谱变换。 |
| **`DeepKernelBench`** | 美国橡树岭国家实验室（ORNL） | 4 大类超算科学 AI（Attention、GEMM、GNN、FNO/AFNO） | 偏硬件 profiling，非完整 LLM/Agent 代码生成评测套件。 |
| **`Metal-Sci`** | ICML DL4Code Workshop | 10–12 题 / 6 范式（Stencil、N-Body、LBM、Neighbor-List、PDE、FFT） | 目标为 Apple Silicon Metal，但其 **Roofline 锚定 + Held-out 泛化尺寸** 思想值得借鉴。 |
| **通用 CUDA Bench** (`KernelBench` / `Robust-kbench` / `SOL-ExecBench` / `ComputeEval`) | Stanford / Sakana / NVIDIA | 通用神经网络层与原生 CUDA 编程 | 缺少 AI4Sci 特有的谱变换、高阶自动微分、3D 对称等变、粒子力场与 FP64/复数物理算子。 |

**核心结论**：目前国内外**尚无覆盖全学科、跨 CUDA 与华为昇腾、且具备权威上游源码金标准的统一 AI4Sci KernelBench**，且华为官方 `CANN Bench` 在 AI4Sci 赛道完全空白，立项与合入空间明确。

---

## 二、算子筛选标准、调研来源与查重体系

### 2.1 算子准入标准（5 条硬门槛 + 3 项优先级加分）

#### 五条准入硬门槛（Pass/Fail）
1. **真实模型溯源（Source-Grounded）**：必须源自公开发表的高影响力 AI4Sci 模型或生产级科学计算库（能落到具体 GitHub 仓库、论文顶刊/顶会与源码模块），拒绝凭空编造的玩具算子。
2. **实测性能瓶颈（Profiling-Verified）**：在真实训练或推理中占端到端耗时显著比例，或因中间激活膨胀触发显存墙（OOM）。
3. **AI4Sci 领域区分度（非通用 DL 冗余）**：严格排除已在 `CANN Bench Season 2` / `KernelBench` 中充分覆盖的通用算子（普通 `MatMul`、`Softmax`、`SwiGLU`、`LayerNorm`、`FlashAttention`、`Conv2D`、单向 `Mamba` 等），必须具备科学计算特有属性（谱变换/FFT、高阶自动微分、物理对称/等变性、球面/非结构化网格、粒子截断邻域与保守力、高维 Pair 缩并或高精度需求）。
4. **明确底层优化空间（Optimizable）**：标准 PyTorch Eager（甚至 `torch.compile`）因碎片化 Kernel Launch、HBM 频繁往返、不规则访存或编译器不支持（如 `torch.compile` 不支持 double backward）导致效率低下，手写或 Agent 生成自定义核有显著加速或降显存潜力。
5. **可独立剥离与封闭验证（Self-Contained & Verifiable）**：能够从大型仿真引擎（如 LAMMPS/OpenFOAM 完整进程）中剥离为纯 Tensor 算子，数学语义无歧义，支持自动化数值精度与物理性质检验。

#### 三项优先级加分（决定 `P0` / `P1` / `P2` 排期）
* **跨模型复用度（母算子优先）**：一个算子决定一整族模型速度的优先列为 `P0`（如 `FNO`/`FFT`、`Laplacian`/`PINN Residual`、`SphericalHarmonics`/`CG TensorProduct`、`TriMul`/`TriangleAttention`、`RealSHT`、`PBC NeighborList`）。
* **包含反向 / 高阶导价值**：AI4Sci 训练的核心痛点常在 Backward（如分子动力学保守力 $\mathbf{F}=-\nabla_{\mathbf{r}} E$、PINN 二阶导与参数反传）。
* **昇腾 NPU 双面价值**：兼顾 **`Batch1_NPU_Friendly`**（规则/半规则、FP32/BF16、Cube/Vector 融合收益极高，便于率先合入 `CANN Bench` 出亮眼加速比）与 **`Batch2_NPU_Challenge`**（稀疏、动态邻域、高阶导、FP64，用于牵引 CANN 演进）。

---

### 2.2 四条系统化调研来源（广度 × 精度）

1. **渠道 A（广度）：18 个大厂与开源定制算子库**——“工程师只为真正痛到不行的算子手写底层核”：
   * **NVIDIA CUDA-X / AI4Sci**：`cuEquivariance`、`torch-harmonics`、`PhysicsNeMo` (`PhysicsNeMo-Mesh`)、`nvalchemiops` (ALCHEMI)、`NVIDIA Warp`、`cuQuantum` (`cuTensorNet`/`cuStateVec`)
   * **华为昇腾生态**：`MindScience`（`MindSPONGE` / `MindFlow` / `MindEarth` / `MindChemistry` / `MindElec` / `MindQuantum`）+ **`CANN ops-fft`**（Stockham 矩阵化 NPU FFT）
   * **开源科学算子库**：`neuraloperator` (`TurboFNO`)、`OpenEquivariance`、`EquiTriton`、`e3nn`、`DeePMD-kit`、`vesin`、`torch-pme`、`DeepSpeed4Science`、`OpenFold`/`FastFold`、`FlashFFTConv`、`cufinufft`/`torchkbnufft`、`gpu4pyscf`、`folx`、`PyG/torch-scatter/sparse/cluster`
2. **渠道 B（广度）：已有科学 Benchmark 与经典计算范式交叉对照**：
   * 完整审计 `CANN Bench Season 2`、`SciKernelBench`、`VitaKernels`、`DeepKernelBench`、`Metal-Sci`、`GPU MODE BioML (TriMul)` 以及 `Berkeley 13 Dwarfs`。
3. **渠道 C（精度）：顶流开源模型与顶刊/顶会代表工作溯源**：
   * 69 个主基准算子全部绑定至经核实的知名代表工作与纯 PyTorch 上游源码（覆盖 *Nature*、*Science*、*Nature Methods*、*Nature Machine Intelligence*、*ICML*、*NeurIPS*、*ICLR*、*SC* 等，完整对照见 [`docs/operator_domains_and_works.md`](./operator_domains_and_works.md)）。
4. **渠道 D（精度）：真实 GitHub Issues 与编译器断层痛点**：
   * `pytorch/pytorch#91469`（AOTAutograd 不支持 double backward）、`#176077`（`vmap+compile+jvp` 失败）、`#204825`（自定义 `autograd.Function` 二阶导静默丢项）
   * `bytedance/Protenix#379`（TriAttention 非对齐长度 `S` 下反向 `NaN` 梯度与 mask 哨兵 Bug）、`jwohlwend/boltz` / `chai-1` / `openfold`（2000+ 残基 Pair 显存墙与 Triton 版本锁）
   * `facebookresearch/fairchem#2305`（UMA 批量推理 Launch-bound 与大体系 MD OOM）、`mir-group/nequip#621`（非周期邻域 $O(N^2)$ 爆炸）、`ACEsuit/mace#1474`（`cuEquivariance` 算子迁移问题）

---

### 2.3 查重与归并审计规则

* **严格剔除**：与 `CANN Bench Season 2` 重复的全部通用 DL 算子；不可独立剥离的系统外围组件（完整 LAMMPS/OpenFOAM 主循环、数据 IO 管线）；仅改变输入尺寸/维度的冗余拆题（如 `SciKernelBench` 按 1D/2D/3D 与 Small/Medium/Large 展开的 144 题，统一收口为规范算子 + `cases.yaml` 多尺寸测例）。
* **多源同质算子归并（Canonicalization）**：
  * `e3nn` + `cuEquivariance` + `OpenEquivariance` 的 CG 张量积 $\rightarrow$ `cg_channelwise_tensor_product`（与降阶为 $O(L^3)$ 的 `so2_equivariant_conv` 保持分离）
  * `vesin` + `nvalchemiops` + `MindSPONGE.NeighborList` + `torch_cluster.radius_graph` $\rightarrow$ `pbc_cell_list_neighbor_search`（统一要求支持周期性边界条件 PBC）
  * `DS4Sci_EvoformerAttention` + `cuEquivariance.triangle_attention` + `Protenix TriAttention` $\rightarrow$ `triangle_self_attention`
  * `torch_scatter` + `PhysicsNeMo.Adjacency` + `GraphCast` 边聚合 $\rightarrow$ `segmented_scatter_reduce`（不规则变长 CSR/Offset 分段归约）
  * `torch-pme` + `MindSPONGE.PME` + `CACE-LES` $\rightarrow$ 按算法复杂度拆分为 `ewald_reciprocal_sum`（直算倒空间）与 `pme_full_bspline_fft_force`（B-spline 网格散布 + 3D FFT + 力插值）

---

## 三、正交三维分类体系（69 个主基准标准算子全景）

### 3.1 为什么采用「数学范式为主分类 + 科学域为多标签」？

如果按学科（生物/气象/物理）建主目录，同一底层计算原语会出现严重归类打架——例如 **FFT** 同时服务流体（FNO）、气象（SFNO）、分子模拟（PME）、基因组（FlashFFTConv）、冷冻电镜/MRI（NUFFT）；**PINN** 横跨流体（`MindFlow`）、电磁（`MindElec`）、固体力学、热传导。

因此本基准采用**正交三维解耦体系**（22 列字段定义见 [`catalog/schema.md`](../catalog/schema.md)）：
1. **主分类（目录唯一归属）= 6 大计算数学 / 算子范式（`M1`–`M6`）**：决定底层 GPU/NPU 优化套路，直接对齐华为 CANN 算子库架构；
2. **业务多标签（Metadata 字段）= `science_domains` + `mindscience_suites`**：一键检索任意学科或华为 `MindFlow` / `MindElec` / `MindEarth` / `MindSPONGE` / `MindChemistry` / `MindQuantum` / `CANN ops-fft`；
3. **纵向难度梯度 = 严格对齐华为 `CANN Bench` 硬件计算单元口径（L1–L5）**：L1 纯 Vector 单原语 $\rightarrow$ L2 纯 Vector 复合（严禁矩阵乘 Cube）$\rightarrow$ L3 Cube+Vector 混合与复杂 Tiling $\rightarrow$ L4 单 Kernel 内 Cube–Vector 深度融合流水线 $\rightarrow$ L5 有状态递推 / 动态稀疏 / 多阶段强数据依赖 / 数据驱动控制流挑战。

### 3.2 T 型战略结构与 69 算子分布矩阵

采用 **「两大深度旗舰线（M1 FFT + M2 PINN）全阶梯打透 + 四大生态广度核心（M3–M6）精选代表」** 的 T 型结构（100% 具备纯 PyTorch 上游参考实现，零离线 `.pt` 依赖）：

| 主分类（`math_category`） | 定位 | L1 | L2 | L3 | L4 | L5 | 小计 | 主线 / FP64 拓展 | P0 / P1 / P2 |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`M1_Spectral_FFT`** | ★ **旗舰主线 1** | 0 | 3 | 8 | 4 | 2 | **17** | 15 / 2 | 10 / 7 / 0 |
| **`M2_Autodiff_PDE_PINN`** | ★ **旗舰主线 2** | 1 | 0 | 11 | 5 | 2 | **19** | 18 / 1 | 7 / 10 / 2 |
| **`M3_Equivariant_Tensor`** | 生态核心 | 1 | 2 | 1 | 4 | 1 | **9** | 9 / 0 | 6 / 3 / 0 |
| **`M4_HighDim_SciAttention`** | 生态核心 | 0 | 1 | 6 | 6 | 0 | **13** | 13 / 0 | 7 / 4 / 2 |
| **`M5_Mesh_Particle_Sparse`** | 生态核心 | 2 | 3 | 4 | 1 | 0 | **10** | 9 / 1 | 4 / 4 / 2 |
| **`M6_SciLinAlg_Quantum`** | 生态前沿 | 0 | 0 | 1 | 0 | 0 | **1** | 0 / 1 | 1 / 0 / 0 |
| **总计** | — | **4** | **9** | **31** | **20** | **5** | **69** | **64 / 5** | **35 / 28 / 6** |

* **难度结构同构于华为 `CANN Bench Season 2`**（`2/13/27/13/5`）：L1–L2（13 题）严格限定为纯 Vector Core 算子（不含矩阵乘），L3–L4（51 题，占 73.9%）聚焦 Cube+Vector 混合与深度流水融合，L5 恰好同为 5 道前沿硬骨头。
* **昇腾合入分批**：主基准全库 `Batch1_NPU_Friendly` **50 题**、`Batch2_NPU_Challenge` **19 题**。

### 3.3 双旗舰主线设计亮点
* **旗舰 1：`M1_Spectral_FFT`（17 题，详见 [`flagship_m1_fft.md`](./flagship_m1_fft.md)）**
  * 打通“**纯 Vector 片上 1D 蝶形 & 非 2 幂次 Mixed-Radix（L2）$\rightarrow$ 2D/3D RFFT & Stockham 矩阵化上 Cube/Tensor Core & 截断复数 CGEMM & DCT/DST 泊松 & FNO-2D & RealSHT（L3）$\rightarrow$ FlashFFTConv & FNO-3D & Vector SHT & DISCO（L4）$\rightarrow$ 全链路 PME & FP64 3D FFT（L5）**”完整阶梯，直接对标 `CANN ops-fft` 并与 Season 2 的 `fft_conv` 形成广度与矩阵化路径互补。
* **旗舰 2：`M2_Autodiff_PDE_PINN`（19 题，详见 [`flagship_m2_pinn.md`](./flagship_m2_pinn.md)）**
  * 完整吸收 `TorchPhysics` / `SciKernelBench` 全部 8 类微分原语与核心残差（去水分合并维度变体），并**系统性超越 `SciKernelBench`**：补齐现代 PINN 前端（`pinn_activation_deriv_fused`、`fourier_feature_encoding_deriv`）、刚性化学 ODE（`stiff_ode_chemical_kinetics_residual`）、电磁 3D 旋度与 Maxwell/Helmholtz（直连华为 `MindElec`）、高维 Forward Laplacian（`folx`, *Nature Machine Intelligence 2024*）及 Neural ODE 伴随法，且**支持网络权重反向梯度校验**。

---

## 四、金标准（Gold Standard）设置与昇腾跨平台方案

### 4.1 核心铁律：源码级真·金标准（Source-Grounded），拒绝 Agent 凭空编造

每一道题的 `golden.py` 必须严格绑定**真实、权威的上游开源仓库代码**，而非由 Agent 凭记忆手写数学公式。在实测核查 `neuraloperator/neuraloperator` 官方源码时，我们就直接抓出了手搓版与真实工业金标准的 **3 处实质差异**：
1. Caltech 官方 `SpectralConv` 默认采用 **`fft_norm="forward"`**（而非 `"ortho"`）；
2. 官方通过 **`fftshift` + 单块居中权重 `(C_in, C_out, M1, M2)`** 替代早期上下两角双权重；
3. 官方逆变换默认开启 **`enforce_hermitian_symmetry=True`**（先沿 `H` 做 `ifftn`，显式清零 0 频与偶长度 Nyquist 频虚部，再沿 `W` 做 `irfft`，消除 GPU 条纹伪影）。

因此，每道题必须配套 **`provenance.yaml`** 钉死血统：
```yaml
upstream_repo: https://github.com/neuraloperator/neuraloperator
commit_sha: a6648eeeb60fe0837f2d7d021517a945a159a0c8
source_file: neuralop/layers/spectral_convolution.py
symbol: SpectralConv
license: MIT
verified_against_upstream: true
```

#### 已核实的核心权威上游源（首批旗舰主线）
| 算子家族 | 权威上游仓库 | 已核实 Commit SHA | 协议 | 核心参考文件 |
| :--- | :--- | :--- | :---: | :--- |
| **FNO 2D / 3D & 频域截断** | `neuraloperator/neuraloperator` | `a6648eeeb60fe0837f2d7d021517a945a159a0c8` | MIT | `neuralop/layers/spectral_convolution.py` |
| **PINN 微分原语 & PDE 残差** | `Qewton-Labs/torchphysics` *(原 `boschresearch/torchphysics`)* | `fc2219419686ed717a3e2840c505012f65394ad6` | Apache-2.0 | `src/torchphysics/utils/differentialoperators/differentialoperators.py` |
| **球面谐波 SHT / DISCO** | `NVIDIA/torch-harmonics` | `4a1c0165b8ea47bf6249306df32ff4cdfbd5e254` | BSD-3-Clause | `torch_harmonics/sht.py`, `convolution.py` |
| **超长序列 FFT 卷积** | `HazyResearch/flash-fft-conv` | `b8771028717f46d5b22cbb8e12833f35033d621b` | Apache-2.0 | `flashfftconv/flash_fft_conv.py` |
| **纯基础 FFT / DCT / DST** | PyTorch (`torch.fft`) / SciPy (`scipy.fft`) | 标准发行版 | BSD | 底层数学标准库（FP64） |
| **其他生态（M3–M5）** | `e3nn/e3nn`, `ACEsuit/mace`, `facebookresearch/fairchem`, `aqlaboratory/openfold`, `jwohlwend/boltz`, `thuml/Transolver`, `lab-cosmo/torch-pme`, `microsoft/folx` | 落地时逐题锁定 SHA | MIT/Apache | 各自纯 PyTorch Reference 路径 |

---

### 4.2 面向昇腾 NPU（无高性能 FP64）的跨平台解耦架构（100% 兼容 `CANN Bench`）

华为官方 `CANN Bench` 规定：每道题必须提供**零外部依赖的纯 PyTorch `golden.py`**，且**默认以 `fp64_cpu` 跑精度真值**（`bench_registry.py` 默认配置），不支持离线 `.pt` 静态答案文件（因为官方评测需要在线计算 Hidden 测例、支持防作弊随机扰动重算，并在小值/相消区同跑 CPU 原精度参照）。

因此，本基准主集（69 题）**全部严格限定为上游自带纯 PyTorch 参考实现的算子**，将“精度对比”和“速度对比”彻底解耦：

```text
[CPU 在线现算]     纯 PyTorch golden.py (IEEE-754 FP64) ──► 唯一跨硬件精度标准答案
                                                                  │
                                                    误差比对 (MERE / MARE / atol / rtol)
                                                                  ▲
[昇腾 NPU / GPU]   同一份 PyTorch (FP32/BF16/FP16) & 待测 Kernel ──► 候选输出 + NPU 纯 Kernel 耗时 (对标 HAP)
```

* **精度对比（CPU FP64）**：跑在宿主机 CPU 上并将浮点输入升至 FP64 现场算出标准答案，避免参考代码本身在 NPU 低精度（FP16/BF16）下溢出或精度失真；同时天然支持动态隐藏测例与防作弊复测。
* **性能对比（NPU 原精度）**：把同一份 PyTorch 参考代码放到昇腾 NPU 上以原精度（`FP32 / BF16 / FP16`，`compute_dtype=None`）运行作为速度基线（有 CANN 官方算子时同步对比官方算子），**绝不拿 NPU 耗时与 CPU 耗时对比**；性能上限对标华为 `CANN Bench` 的 **HAP（硬件锚定性能）**。

---

### 4.3 仅含 C/C++/CUDA 上游库算子的隔离处理（移入库存）

为确保主基准 100% 兼容 `CANN Bench` 的纯 `import torch` 在线执行规范、避免维护离线 `.pt` 数据包，原本仅依赖 C/C++/Fortran/CUDA 专属库（无轻量纯 PyTorch 上游实现）的 **10 个 `Mode_B` 算子**已从主基准移除，统一归档至库存表 [`catalog/operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)，**不列入主基准**：

* `M1`（1 个）：`nufft_2d_3d_kaiser_bessel`（`cuFINUFFT`）
* `M3`（2 个）：`deepmd_tabulate_descriptor`（`DeePMD-kit`）、`tensor_network_hyper_contraction`（`cuTensorNet`）
* `M5`（4 个）：`dft_d3_bj_dispersion_correction`（`s-dftd3`）、`pbc_cell_list_neighbor_search`（`vesin`）、`mpm_p2g_g2p_bspline_transfer`（`Warp`/`DiffTaichi`）、`bvh_spatial_query_barycentric_interp`（`Warp`/`PhysicsNeMo-Mesh`）
* `M6`（3 个）：`statevector_fused_multiqubit_gate`（`cuStateVec`）、`dft_xc_grid_orbital_contraction`（`PySCF/libxc`）、`gaussian_eri_4center_integral`（`PySCF/libcint`）

主基准内留存的 **69 个算子**中，58 个为常规 `Mode_A`，11 个为 `Mode_A_CacheLarge`（同样为 100% 纯 PyTorch 在线 `golden.py`，仅提示超大测例在本地反复调试时可按需缓存）。

---

### 4.4 单题文件约定与三道质量自检

每道题按 `tasks/<math_category>/<cann_level>/<op_name>/` 组织，保持极简与框架解耦：
* `provenance.yaml`：上游仓库、Commit SHA、源文件、符号名、License 与 1:1 数值对齐记录；
* `api_desc.md`：数学公式、物理约定（FFT 归一化/边界条件/相位）与输入输出张量契约；
* `cases.yaml`：Public 调试测例 + Hidden 隐藏泛化测例（刻意包含非 2 幂次尺寸与非对齐边界）；
* `golden.py`：提供统一的 `get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置 `self_test()`。

每个 Golden 合并前须通过**三道自检**：
1. **上游 1:1 交叉对齐**：与锁定 Commit 的上游原库对同一随机输入比对误差 $< 10^{-6}$（FP32）/ $< 10^{-12}$（FP64）；
2. **数学解析解 / 物理守恒检验**：如 FFT 的余弦峰打靶、Parseval 能量守恒与 IRFFT 往返误差；PINN 的闭式拉普拉斯、Burgers 精确行波解析解残差 $< 10^{-13}$；
3. **数值梯度自检**：在小尺度 FP64 上通过 `torch.autograd.gradcheck`（验证前向与参数反向梯度自洽）。

---

## 五、评测建议与后续执行路线（非强制，预留接入华为 `CANN Bench`）

* **评测标准仅作为建议沉淀于 [`docs/evaluation_guidelines.md`](./evaluation_guidelines.md)**：不绑定死特定执行器；未来接入华为 `CANN Bench` 时直接复用其子进程隔离、DVFS 稳频、L2 Cache 清空与 HAP 三维评分，仅按需叠加 AI4Sci 可选扩展（如 FFT 防透传/Parseval 校验、PINN `Raw-vs-Honest` 5 类作弊审计与可选权重反向校验）。
* **当前执行节奏**：
  1. **Phase 1（进行中）**：在昇腾端先锁定 M1/M2 首批 **6–10 道 `Mode_A` 源码级金标准**，跑通宿主机 CPU FP64 真值与 `torch_npu` 基线，并用端侧 `seam` Agent 完成第一轮算子生成与 NPU 实测闭环；
  2. **Phase 2**：根据第一轮 `seam` 实测反馈迭代题面与尺度，批量铺齐 M1/M2 全部 `Mode_A` P0 与 M3–M5 昇腾高适配 P0（共约 25 题），对齐华为 `CANN Bench` AI4Sci Track 提交流程；
  3. **Phase 3**：补齐 `Batch2_NPU_Challenge` 稀疏/高阶导挑战集，形成完整的 64 道昇腾主线（+ 5 道 FP64 拓展）纯 PyTorch AI4Sci 跨平台基准。
