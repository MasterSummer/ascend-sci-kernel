<div align="center">

# `ascend-sci-kernel` (ASK)

### **AI for Science Cross-Hardware (CUDA / Triton / Ascend NPU) Kernel Benchmark**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Core Operators](https://img.shields.io/badge/Core_NPU_Ops-82_(%2B5_FP64)-059669.svg)](./catalog/operators_v2.csv)
[![Test Cases](https://img.shields.io/badge/Test_Cases-4%2C100_(1%2C640P_%2B_2%2C460H)-2563eb.svg)](./tasks/README.md)
[![Pinned Repos](https://img.shields.io/badge/Pinned_Upstream_Repos-32_(69.9k★)-7c3aed.svg)](./catalog/upstream_models_v1.yaml)
[![CANN Bench](https://img.shields.io/badge/CANN_Bench_§4.4-82%2F82_CPU_PASS-10b981.svg)](./docs/cpu_precision_and_alignment_audit.md)
[![Website](https://img.shields.io/badge/Project_Website-GitHub_Pages-0ea5e9.svg)](https://mastersummer.github.io/ascend-sci-kernel/)

[**🌐 项目官网（82 算子交互浏览器）**](https://mastersummer.github.io/ascend-sci-kernel/) ·
[**📊 在线 14 页 PPT**](https://mastersummer.github.io/ascend-sci-kernel/ask_operator_selection_slides.html) ·
[**🏆 跨库复现权威背书报告**](./docs/operator_importance_endorsement.md) ·
[**📈 量化统计总表**](./docs/authority_quant_summary.md) ·
[**🧪 CPU 精度与上游对齐审计**](./docs/cpu_precision_and_alignment_audit.md)

</div>

---

> 面向 **AI for Science (AI4Sci)** 的跨硬件（CUDA / Triton $\rightarrow$ 华为昇腾 AscendC / TileLang-Ascend）底层算子评测基准。  
> 评测协议、目录契约与 L1–L5 硬件分级深度对齐 **华为官方 `CANN Bench`（`arXiv:2607.20518`）** 并直连 **SEAM**，系统填补 `CANN Bench` 当前在科学计算领域的算子空白。

---

## 一、为什么构建 ASK？五组最硬的权威背书数字

| 量化维度 | `ASK v1.1` 实测结果 | 核心价值 |
| :--- | --: | :--- |
| **去重主线规模** | **82 道** `Core_NPU_Native`（+5 道 FP64 拓展 = 87 题） | 剔除所有 `CANN Bench` 通用 DL 算子，每题 50 测例共 **4,100 测例** |
| **跨生态复现频次** | **443 次复现**（均值 **5.40 库/题**，最高 **11 库**） | **97.6%（80/82）** 在 $\ge 4$ 个独立库/模型中复现，是 AI4Sci 真正的计算“最大公约数” |
| **大厂手写底层核实证** | **57 / 82（69.5%）** 已有定制 CUDA/Triton/AscendC 核 | 覆盖 NVIDIA / Microsoft / Meta / OpenMM / Deepwave / TorchANI / 华为等，直指昇腾 NPU 真实空白 |
| **学术引文与真实装机** | **32 个锁 SHA 仓库（69,884★）** · **15.27万+ 引用** · **350万+ PyPI/月** | 通过 [`audit_upstream_usage.py`](./scripts/audit_upstream_usage.py) 实时验活，彻底剔除无人维护的玩具库 |
| **源码 1:1 对拍 & CPU 精度** | **48 / 82（58.5%）** 源码 1:1 对拍（中位 FP64 误差 **`1.87e-16`**） | **82 / 82** 本机 CPU `CANN Bench` §4.4（1,752/1,752）与 SEAM 导出 100% PASS |

详细逐题证据见：[operator_importance_endorsement.md](./docs/operator_importance_endorsement.md) · [authority_quant_summary.md](./docs/authority_quant_summary.md) · [live_usage_audit_32_repos.md](./docs/live_usage_audit_32_repos.md)

---

## 二、核心架构：T 型「数学范式主分类 × 科学域多标签 × CANN L1–L5」

传统按学科建目录会导致同一底层原语（如 FFT、自动微分）散落在多个学科中。本项目采用**正交三维解耦体系**：

| 数学范式主目录（`math_category`） | 定位 | 昇腾主线 | FP64 拓展 | 源码 1:1 对拍 | 平均跨库复现 | 代表算子与上游仓库 |
| :--- | :---: | :-: | :-: | :-: | :-: | :--- |
| **`M1_Spectral_FFT`** | ★ 旗舰 1 | **18** | 2 | **9** (50.0%) | 5.28 | FNO-2D/3D (`neuraloperator`), SFNO/DISCO (`torch-harmonics`), AFNO, FlashFFTConv, NUFFT (`torchkbnufft`), Radon CT (`deepinv`), STFT (`Ascend#194`), PME |
| **`M2_Autodiff_PDE_PINN`** | ★ 旗舰 2 | **21** | 1 | **12** (57.1%) | 5.05 | 微分原语 (`TorchPhysics`), DeepONet (`DeepXDE`), KAN (`pykan`), Forward Laplacian (`folx`), Neural ODE (`torchdiffeq`), Milstein SDE (`torchsde`), NS/Maxwell/Helmholtz |
| **`M3_Equivariant_Tensor`** | 生态核心 | **13** | 0 | **8** (61.5%) | 5.62 | 球谐/Wigner-D/CG (`e3nn`), MACE, `SO(2)` & UMA MOLE (`fairchem#2305`), AEV (`torchani`), EGNN, `SO(3)/SE(3)` 李群 (`pypose`/`RFdiffusion`) |
| **`M4_HighDim_SciAttention`** | 生态核心 | **15** | 0 | **11** (73.3%) | 6.00 | TriMul/TriAttn/OPM/IPA (`openfold`), PairBias (`boltz`), Swin3D (`aurora`/盘古), Transolver, ProteinMPNN, Enformer, Hyena, 球面 S2 注意力 (`torch-harmonics#377`) |
| **`M5_Mesh_Particle_Sparse`** | 生态核心 | **15** | 1 | **8** (53.3%) | 5.27 | 地震波 FDTD+PML (`deepwave`), DFT-D3 (`tad-dftd3`), 单细胞 ZINB (`scvi-tools`), Sinkhorn OT (`geomloss`), 3D ConvTranspose (`nnUNet`/`Ascend#52`), 分块 GNO (`#726`), LBM, Ewald |
| **`M6_SciLinAlg_Quantum`** | 拓展前沿 | 0 | 1 | — | — | Batched Slater $\log|\det|$ 与求逆 (`FermiNet`, FP64 暂缓) |
| **合计** | — | **82** | **5** | **48 (58.5%)** | **5.40** | 难度分布 L1–L5：`4 / 10 / 40 / 23 / 5`（高度同构于 `CANN Bench Season 2`） |

---

## 三、快速上手（Quick Start）

```bash
git clone https://github.com/MasterSummer/ascend-sci-kernel.git
cd ascend-sci-kernel

# 1. 全量 82 题自测（纯 Torch AST 校验、5 件套契约、cases.csv 同步、self_test 与 CANN §4.4）
python3 scripts/verify_goldens.py --native-check

# 2. 在昇腾 910B3 NPU（或 CUDA/CPU）上执行官方 §4.4 三分区精度 + L2 flush 计时评测
#    注：昇腾默认关闭 HF32 以保证严格 FP32 精度（可通过 --allow-hf32 开启）
python3 scripts/eval_candidate.py \
  --task tasks/M1_Spectral_FFT/L3/fno_2d_spectral_conv \
  --candidate golden --device npu:0 --cases all --warmup 5 --repeat 20

# 3. 一键导出华为 CANN Bench 官方目录（tasks/level1..5 + suite_manifest.json），直连 SEAM 82/82 加载
python3 scripts/export_cann_bench_suite.py --out /opt/data/ask_cann_bench

# 4. 实时复验 32 个上游仓库的 GitHub Stars / PyPI 30天下载 / OpenAlex 实测引文
python3 scripts/audit_upstream_usage.py --scope existing

# 5. 本机全量 82 题 CPU 精度与上游 1:1 对齐审计
python3 scripts/audit_cpu_precision_and_alignment.py --out-md docs/cpu_precision_and_alignment_audit.md
```

---

## 四、目录结构

```text
ascend-sci-kernel/
├── LICENSE                                 # Apache License 2.0 开源协议
├── CONTRIBUTING.md                         # 新算子准入五门槛、6 件套契约与提交流程指南
├── README.md                               # 项目总览（本文件）
├── catalog/
│   ├── operators_v2.csv                    # 87 个纯 PyTorch 主基准算子总表（82 Core_NPU_Native + 5 Extended_FP64_Deferred）
│   ├── operators_backlog_non_pytorch.csv   # 8 个仅含 C/C++/CUDA 上游库的库存备用算子（确保主线 100% 兼容 CANN Bench）
│   ├── upstream_models_v1.yaml             # ★ 32 个真实 AI4Sci 生产模型/权威库登记表（累计 69,884★，全 40 位 Commit SHA）
│   ├── expansion_candidates_v1_1.yaml      # 验活候选池与真实使用度审计元数据（含 PyPI/OpenAlex/Issue 映射）
│   └── schema.md                           # CSV 字段字典与枚举值规范
├── docs/
│   ├── index.html                          # ★ GitHub Pages 项目官网（82 算子交互式筛选浏览器 + 图表 + BibTeX）
│   ├── ask_operator_selection_slides.html  # ★ 14 页离线可播放 HTML PPT（v0.1 → v1.1 遴选方法论与五维背书，支持导出 PDF）
│   ├── operator_importance_endorsement.md  # ★ 82 题跨库复现频次（443 次/均值 5.4 库）与大厂手写核权威背书总报告
│   ├── authority_quant_summary.md          # ★ 算子权威性量化背书报告（筛选漏斗、顶刊/OpenAlex 引用、PyPI 30天下载、1:1 对拍）
│   ├── cpu_precision_and_alignment_audit.md# ★ 全量 82 题本机 CPU 三分区精度（1,752 测例 100% PASS）与上游对齐审计总表
│   ├── live_usage_audit_32_repos.md        # ★ 32 个锁 SHA 上游仓库实时验活数据存档快照
│   ├── ask_overview.md                     # ASK 一页式精简总览（Task / Case / Golden）
│   ├── v1_pipeline_stage1_models.md        # 业界四步流水线 Stage 1 报告
│   ├── design_report_v2.md                 # 综合设计总报告（遴选标准、查重归并、纯 PyTorch 金标准方案）
│   ├── taxonomy_v2.md                      # v2 分类总纲与华为 CANN Bench 合入路线图
│   ├── operator_domains_and_works.md       # 算子适用领域与知名代表工作全景表
│   ├── evaluation_guidelines.md            # 评测标准参考建议（20 Public + 30 Hidden 双轨规范）
│   ├── flagship_m1_fft.md                  # 旗舰主线 1：FFT & 谱变换 L1-L5 全阶梯设计
│   └── flagship_m2_pinn.md                 # 旗舰主线 2：PINN / ODE / PDE L1-L5 全阶梯设计
├── scripts/
│   ├── cann_precision.py                   # 华为 CANN Bench 官方 §4.4 三分区精度判定（正常区三方比值 + 小值/相消回退）
│   ├── verify_goldens.py                   # 82 题全量自测、AST 纯 Torch 检查、5 件套契约与 cases.csv 校验
│   ├── eval_candidate.py                   # 官方口径 CPU/CUDA/Ascend NPU 评测器（默认关 HF32、compare:false、L2 flush + 计时）
│   ├── export_cann_bench_suite.py          # 一键导出标准 CANN Bench 目录（level1..5 + suite_manifest.json），直连 SEAM
│   ├── fetch_upstream_sources.py           # 按 upstream_models_v1.yaml 锁定 SHA 拉取上游真实 .py 源码并生成 SHA256 清单
│   ├── audit_upstream_usage.py             # 实时验活脚本：拉取 GitHub / PyPI 30天下载 / OpenAlex 学术引用
│   ├── compute_operator_importance.py      # 跨库复现频次、大厂手写核实证与综合重要性分级自动统计脚本
│   ├── update_task_specs.py                # 一键同步刷新全部 82 题 desc.md 统一规范块
│   ├── audit_cpu_precision_and_alignment.py# 本机全量 82 题 CPU 精度（CANN §4.4 + Direct）与上游对齐审计脚本
│   └── build_docs_site.py                  # 一键重新生成 GitHub Pages 交互官网 docs/index.html
├── tasks/                                  # 82 道昇腾原生主线题（每题 5 件套 + 20P/30H = 4,100 测例；48 道含 provenance.yaml）
│   └── README.md                           # 82 题清单、6 件套契约与 SEAM 导出说明
└── research/                               # v1 早期调研归档（历史记录）
```

---

## 五、版本里程碑

* **[`v0.1`](https://github.com/MasterSummer/ascend-sci-kernel/tree/v0.1)**（`a6c01f5`）：首批 64 道纯 PyTorch 昇腾原生主线题（3,200 测例）+ CANN Bench / SEAM 全量适配基线，已在昇腾 910B3 完成端到端验证。
* **`v1.0-stage1`**（`38331bb`）：按业界四步流水线锁定 18 个真实 AI4Sci 模型仓库、完成首批 30 题逐行源码抽离（`provenance.yaml`），补齐 CANN §4.4 三方比值、910B3 HF32/OpenBLAS 修复与 `earth_3d` $\le 8\text{D}$ 约束。
* **`v1.1`**（当前 `main`）：经四维验活与跨库复现背书，去重并入 18 道高权威新算子（含 `Deepwave`、`TorchANI`、`DeepONet`、`KAN`、`torchsde`、`EGNN`、`PyPose`、`FAIRChem UMA MOLE`、`Enformer`、`scVI`、`GeomLoss`、`DeepInverse`、`nnU-Net 3D`、`分块 GNO`、`球面 S2 注意力`、`STFT` 及库存升级的 `torchkbnufft` NUFFT、`tad-dftd3` DFT-D3）；全量 82 题统一规范、本机 CPU 精度 1,752/1,752 PASS，开源 **Apache-2.0** 并上线交互式项目官网。

---

## 六、开源协议与引用（License & Citation）

本项目采用 **[Apache License 2.0](./LICENSE)** 开源协议。上游参考仓库均在每道题的 `provenance.yaml` 与 [`catalog/upstream_models_v1.yaml`](./catalog/upstream_models_v1.yaml) 中清晰标明原始仓库、40 位 Commit SHA 与许可证。

```bibtex
@misc{ascend_sci_kernel_2026,
  title        = {ASK (ascend-sci-kernel): An Authoritative Cross-Hardware AI for Science Kernel Benchmark Aligned with CANN Bench},
  author       = {ASK Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/MasterSummer/ascend-sci-kernel}},
  note         = {v1.1: 82 Core NPU-Native Operators, 4,100 Test Cases, 32 SHA-Pinned Flagship AI4Sci Repositories}
}
```
