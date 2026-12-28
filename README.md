# ascend-sci-kernel / ASK（AI for Science Ascend NPU/GPU Kernel Benchmark）

> 面向 **AI for Science (AI4Sci)** 的跨硬件（CUDA / Triton $\rightarrow$ 华为昇腾 AscendC / TileLang-Ascend）底层算子评测基准。  
> 评测协议与难度分级深度对齐 **华为官方 `CANN Bench`（L1–L5 + Spec/Golden/Hidden Cases + 硬件锚定性能 HAP）**，同时补齐 `CANN Bench` 当前在科学计算领域的算子空白。

---

## 核心架构：T 型「数学范式主分类 × 科学领域多标签」

传统按学科（生物/气象/物理）建目录会导致同一底层算子（如 FFT、高阶自动微分）散落在多个学科中。本项目采用**正交三维分类体系**：

1. **主分类（目录层级）= 6 大计算数学 / 算子范式（`M1`–`M6`）**——决定底层 GPU/NPU 优化套路，直接对齐华为 CANN 算子库分层逻辑：
   * **`M1_Spectral_FFT`** ★ **旗舰主线 1**：谱变换与 FFT 家族（1D/2D/3D Mixed-Radix FFT、Stockham 矩阵化、DCT/DST、NUFFT、SHT、FNO、FlashFFTConv、PME）
   * **`M2_Autodiff_PDE_PINN`** ★ **旗舰主线 2**：微分算子与 PINN / ODE / PDE 求解家族（激活解析导、一/二阶微分原语、电磁旋度、NS/Deep Ritz/接触/反问题残差、Forward Laplacian）
   * **`M3_Equivariant_Tensor`**：对称群等变与高阶张量缩并（球谐函数、Clebsch-Gordan 张量积、MACE 对称缩并、$SO(2)$ 卷积、张量网络）
   * **`M4_HighDim_SciAttention`**：科学高维交互与物理注意力（`TriMul`、Triangle Attention、PairBias、OuterProductMean、`IPA`、Transolver、盘古/Aurora 3D 移位窗口）
   * **`M5_Mesh_Particle_Sparse`**：网格、粒子力场与稀疏数值计算（3D Stencil、LBM、MPM、PBC Cell-List、LJ/成键/DFT-D3、Segmented Reduce、图 SDDMM+SpMM、PCG）
   * **`M6_SciLinAlg_Quantum`**：科学小矩阵线代与第一性原理量子积分（Batched Slater $\log|\det|$/求逆、4 中心高斯 ERI、DFT XC 网格缩并）
2. **业务标签（Metadata 多标签）= 科学应用域 + 华为 MindScience 套件**——一键过滤某个科研方向或 `MindFlow` / `MindElec` / `MindEarth` / `MindSPONGE` / `MindChemistry` / `CANN ops-fft`。
3. **难度梯度 = 严格对齐 `CANN Bench` 硬件计算单元体系（L1–L5）**——L1 纯 Vector 单原语、L2 纯 Vector 复合（不含 Cube 矩阵乘）、L3 Cube+Vector 混合与复杂多维 Tiling、L4 单 Kernel 内 Cube–Vector 深度融合流水线、L5 有状态递推 / 动态稀疏 / 多阶段强数据依赖 / 数据驱动控制流。

---

## 目录结构

```text
ascend-sci-kernel/
├── README.md                        # 项目总览（本文件）
├── catalog/
│   ├── operators_v2.csv                    # 69 个纯 PyTorch 主基准算子总表（64 Core_NPU_Native + 5 Extended_FP64_Deferred）
│   ├── operators_backlog_non_pytorch.csv   # 10 个仅含 C/C++/CUDA 上游库的库存备用算子（不列入主基准，确保 100% 兼容 CANN Bench）
│   ├── upstream_models_v1.yaml             # ★ v1.0 Stage 1：18 个真实 AI4Sci 生产模型/权威库登记表（锁定 40 位 Commit SHA 与源码路径）
│   ├── expansion_candidates_v1_1.yaml      # ★ v1.1 扩题候选注册表（类 Deepwave 可微物理库 + S/A 级经典里程碑 + 实锤 GitHub Issue 缺口）
│   └── schema.md                           # CSV 字段字典与枚举值规范
├── docs/
│   ├── ask_overview.md                     # ★ ASK 一页式精简总览（Task / Case / Golden）
│   ├── authority_quant_summary.md          # ★ 算子权威性量化背书报告（筛选漏斗、顶刊/OpenAlex 引用、PyPI 30天下载、1:1 对拍精度、v1.1 路线）
│   ├── ask_operator_selection_slides.html  # ★ 14 页离线可播放 HTML PPT（v0.1 vs v1.0 算子遴选方法论与五维权威性背书，支持导出 PDF）
│   ├── v1_pipeline_stage1_models.md        # ★ v1.0 业界四步流水线 Stage 1 报告（真实模型遴选、SHA 锁定、30 题源码级 1:1 抽离规范）
│   ├── design_report_v2.md                 # 综合设计总报告（遴选标准、来源查重、分类体系、纯 PyTorch 金标准方案）
│   ├── taxonomy_v2.md                      # v2 分类总纲、查重审计与华为 CANN Bench 分批合入路线图
│   ├── operator_domains_and_works.md       # 69 个主基准算子适用领域与知名代表工作（Nature/Science/ICML/SC 等）全景表
│   ├── evaluation_guidelines.md            # 评测标准参考建议（20 Public + 30 Hidden 双轨规范，预留无缝对接华为官方 CANN Bench）
│   ├── flagship_m1_fft.md                  # 旗舰主线 1：FFT & 谱变换 L1-L5 全阶梯设计与优化要点
│   └── flagship_m2_pinn.md                 # 旗舰主线 2：PINN / ODE / PDE L1-L5 全阶梯设计
├── scripts/
│   ├── cann_precision.py                   # 华为 CANN Bench 官方 §4.4 三分区精度判定（正常区三方比值 + 小值/相消回退）
│   ├── verify_goldens.py                   # 64 题全量自测、AST 纯 Torch 检查、5 件套契约与 cases.csv 校验
│   ├── eval_candidate.py                   # 官方口径 CPU/CUDA/Ascend NPU 评测器（默认关 HF32、compare:false、L2 flush + 事件计时）
│   ├── export_cann_bench_suite.py          # 一键导出标准 CANN Bench 目录（level1..5 + suite_manifest.json），直连 SEAM
│   ├── fetch_upstream_sources.py           # 按 catalog/upstream_models_v1.yaml 锁定 SHA 拉取上游真实 .py 源码并生成 SHA256 清单
│   └── audit_upstream_usage.py             # ★ 实时验活脚本：拉取 GitHub / PyPI 30天下载 / OpenAlex 学术引用，量化验证仓库真实使用度
├── tasks/                                  # 64 道昇腾原生主线题（每题 5 件套 + 20 Public + 30 Hidden = 3,200 测例；30 道旗舰题含 provenance.yaml）
│   └── README.md                           # 64 题清单、CANN Bench 5 件套契约、provenance.yaml 与 SEAM 导出命令说明
└── research/                               # v1 早期调研归档（历史记录）
```

## 版本里程碑

* **`v0.1`（Git Tag [`v0.1`](https://github.com/MasterSummer/ascend-sci-kernel/tree/v0.1)）**：首批 64 道纯 PyTorch 昇腾原生主线题 + 3,200 测例 + CANN Bench / SEAM 全量适配基线，已在昇腾 910B3 完成端到端验证。
* **`v1.0-stage1`（当前 `main`）**：按照业界四步 Kernel Benchmark 构建流水线启动 Stage 1——锁定 **18 个真实 AI4Sci 生产模型/权威开源库**（40 位 Commit SHA），拉取 30 份真实 `.py` 上游源码，完成 **30 道核心旗舰算子**的逐行纯 PyTorch 抽离（`provenance.yaml` 全量留痕，与上游原码 FP64 1:1 误差 $0 \sim 2.76 \times 10^{-12}$），并同步补齐 `CANN Bench` §4.4 官方正常区三方比值判定、`eval_candidate.py` 910B3 HF32/OpenBLAS 修复及 `earth_3d_shifted_window_attention` $\le 8\text{D}$ 约束。
