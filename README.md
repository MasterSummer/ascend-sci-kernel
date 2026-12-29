<div align="center">

# `ascend-sci-kernel` (ASK)

### **AI for Science Cross-Hardware (CUDA / Triton / Ascend NPU) Kernel Benchmark**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Core Operators](https://img.shields.io/badge/Core_NPU_Ops-82_(%2B5_FP64)-059669.svg)](./catalog/operators_v2.csv)
[![Test Cases](https://img.shields.io/badge/Test_Cases-4%2C100_(1%2C640P_%2B_2%2C460H)-2563eb.svg)](./tasks/README.md)
[![Pinned Repos](https://img.shields.io/badge/Pinned_Upstream_Repos-32_(69.9k★)-7c3aed.svg)](./catalog/upstream_models_v1.yaml)
[![CANN Bench](https://img.shields.io/badge/CANN_Bench_§4.4-82%2F82_CPU_PASS-10b981.svg)](./docs/cpu_precision_and_alignment_audit.md)
[![Website](https://img.shields.io/badge/Project_Website-GitHub_Pages-0ea5e9.svg)](https://mastersummer.github.io/ascend-sci-kernel/)

[**📖 基准总览：怎么选，怎么评 (`ask_overview.md`)**](./docs/ask_overview.md) ·
[**🌐 项目网页（82 算子浏览器）**](https://mastersummer.github.io/ascend-sci-kernel/) ·
[**📊 在线 14 页 PPT**](https://mastersummer.github.io/ascend-sci-kernel/ask_operator_selection_slides.html)

</div>

---

> 面向 **AI for Science (AI4Sci)** 的跨硬件底层算子基准（**82 道昇腾原生主线 + 5 道 FP64 拓展，共 4,100 条测例**），对齐并计划接入华为官方 **`CANN Bench`** 与 **SEAM**。
>
> 👉 **首次阅读请直接看主文档：[`docs/ask_overview.md`](./docs/ask_overview.md)**（讲清「算子怎么选」「Case 怎么定」「参考答案与评测怎么做」，具体大表与审计报告均作为补充资料按需查阅）。

---

## 核心概况

* **算子怎么选**：从 32 个锁定 Commit SHA 的真实科学计算开源库（共 69,884★、12 篇代表作超 15.27 万次引用、核心包 PyPI 月下载超 350 万次）去重收敛出 **82 道昇腾原生主线算子**；跨库累计重复出现 **443 次（平均每题 5.4 个库在用）**，其中 **57/82（69.5%）** 已有大厂或社区专门手写过 CUDA / Triton / AscendC 加速核。
* **算子怎么评**：全部采用纯 PyTorch 参考实现（48/82 已按上游源码 1:1 核对，中位 FP64 误差 `1.87e-16`），每题固定 **20 条 Public + 30 条 Hidden 测例**；测精度走 **CPU FP64 + `CANN Bench` §4.4 三分区判定**（本机 **82/82、1,752/1,752 测例全部通过**），测性能跑在 **昇腾 NPU 原精度**，并支持一键导出直接接入 **SEAM（82/82 加载通过）**。

---

## 快速上手（Quick Start）

```bash
git clone https://github.com/MasterSummer/ascend-sci-kernel.git
cd ascend-sci-kernel

# 1. 全量 82 题校验（纯 PyTorch 检查 + 5 件套格式 + cases.csv 同步 + CANN §4.4）
python3 scripts/verify_goldens.py --native-check

# 2. 昇腾 910B3 NPU 单题评测（官方 §4.4 三分区精度 + 默认关 HF32 + L2 flush 计时）
python3 scripts/eval_candidate.py \
  --task tasks/M1_Spectral_FFT/L3/fno_2d_spectral_conv \
  --candidate golden --device npu:0 --cases all --warmup 5 --repeat 20

# 3. 一键导出为华为 CANN Bench 目录格式（直接给 SEAM 加载）
python3 scripts/export_cann_bench_suite.py --out /opt/data/ask_cann_bench

# 4. 复验上游 32 仓库 PyPI 下载 / GitHub / OpenAlex 引用 & 本机 CPU 精度审计
python3 scripts/audit_upstream_usage.py --scope existing
python3 scripts/audit_cpu_precision_and_alignment.py --out-md docs/cpu_precision_and_alignment_audit.md
```

---

## 仓库目录与文档导航

```text
ascend-sci-kernel/
├── docs/ask_overview.md       # ★ 主文档（先看这里：怎么选、怎么评 + 全部补充资料索引）
├── docs/index.html            # ★ GitHub Pages 项目网页（82 算子交互浏览器）
├── docs/ask_operator_selection_slides.html  # ★ 14 页离线/在线介绍 PPT
├── catalog/                   # 87 主基准总表、32 锁 SHA 仓库、8 库存算子与字段说明
├── tasks/                     # 82 道昇腾原生主线题（每题 50 条测例，共 4,100 条）
├── scripts/                   # 校验、910B3 评测、SEAM 导出、验活与网页生成脚本
├── LICENSE                    # Apache License 2.0
└── CONTRIBUTING.md            # 新算子准入规则与提交流程
```

<details>
<summary><b>展开查看全部补充资料（均已在 <code>docs/ask_overview.md</code> 文末按类别索引）</b></summary>

* **权威性与背书**：[`docs/operator_importance_endorsement.md`](./docs/operator_importance_endorsement.md)（443 次跨库复现与 Top-25 榜） · [`docs/authority_quant_summary.md`](./docs/authority_quant_summary.md)（量化汇总表） · [`docs/live_usage_audit_32_repos.md`](./docs/live_usage_audit_32_repos.md)（32 仓库实时验活快照） · [`docs/operator_domains_and_works.md`](./docs/operator_domains_and_works.md)（领域与代表工作）
* **精度与评测**：[`docs/cpu_precision_and_alignment_audit.md`](./docs/cpu_precision_and_alignment_audit.md)（82 题本机 CPU 精度与上游对齐审计） · [`docs/evaluation_guidelines.md`](./docs/evaluation_guidelines.md)（评测建议） · [`tasks/README.md`](./tasks/README.md)（单题规范与命令）
* **设计归档**：[`docs/design_report_v2.md`](./docs/design_report_v2.md) · [`docs/v1_pipeline_stage1_models.md`](./docs/v1_pipeline_stage1_models.md) · [`docs/flagship_m1_fft.md`](./docs/flagship_m1_fft.md) · [`docs/flagship_m2_pinn.md`](./docs/flagship_m2_pinn.md) · [`docs/taxonomy_v2.md`](./docs/taxonomy_v2.md)

</details>

---

## 开源协议与引用（License & Citation）

本项目采用 **[Apache License 2.0](./LICENSE)** 开源协议；历史冻结基线保留在 Git Tag [`v0.1`](https://github.com/MasterSummer/ascend-sci-kernel/tree/v0.1)，当前最新版本为 [`v1.1`](https://github.com/MasterSummer/ascend-sci-kernel/tree/v1.1)。

```bibtex
@misc{ascend_sci_kernel_2026,
  title        = {ASK (ascend-sci-kernel): An Authoritative Cross-Hardware AI for Science Kernel Benchmark Aligned with CANN Bench},
  author       = {ASK Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/MasterSummer/ascend-sci-kernel}},
  note         = {v1.1: 82 Core NPU-Native Operators, 4,100 Test Cases, 32 SHA-Pinned Flagship AI4Sci Repositories}
}
```
