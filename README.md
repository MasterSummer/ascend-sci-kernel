<div align="center">

# `ascend-sci-kernel` (ASK)

### **AI for Science Cross-Hardware (CUDA / Triton / Ascend NPU) Kernel Benchmark**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Core Operators](https://img.shields.io/badge/Core_NPU_Ops-82_(%2B5_FP64)-059669.svg)](./catalog/operators_v2.csv)
[![Test Cases](https://img.shields.io/badge/Test_Cases-4%2C100_(1%2C640P_%2B_2%2C460H)-2563eb.svg)](./tasks/README.md)
[![Pinned Repos](https://img.shields.io/badge/Pinned_Upstream_Repos-32_(69.9k★)-7c3aed.svg)](./catalog/upstream_models_v1.yaml)
[![CANN Bench](https://img.shields.io/badge/CANN_Bench_§4.4-82%2F82_CPU_PASS-10b981.svg)](./docs/cpu_precision_and_alignment_audit.md)
[![Website](https://img.shields.io/badge/Project_Website-GitHub_Pages-0ea5e9.svg)](https://mastersummer.github.io/ascend-sci-kernel/)

[**📖 核心主文档：怎么选，怎么评 (`ask_overview.md`)**](./docs/ask_overview.md) ·
[**🌐 项目官网（82 算子浏览器）**](https://mastersummer.github.io/ascend-sci-kernel/) ·
[**📊 在线 14 页 PPT**](https://mastersummer.github.io/ascend-sci-kernel/ask_operator_selection_slides.html)

</div>

---

> 面向 **AI for Science (AI4Sci)** 的跨硬件底层算子评测基准（**82 道昇腾原生主线 + 5 道 FP64 拓展，4,100 测例**），严格对齐 **华为官方 `CANN Bench`** 与 **SEAM**。
>
> 👉 **首次阅读请直接看唯一核心主文档：[`docs/ask_overview.md`](./docs/ask_overview.md)**（5 分钟讲清「怎么选」与「怎么评」，其余统计大表与审计报告均作为补充资料按需链接查阅）。

---

## 一眼看懂核心亮点

* **选得硬核且真有人用**：32 个锁 40 位 Commit SHA 的主流 AI4Sci 仓库（69,884★、15.27 万+ OpenAlex 引文、350 万+ PyPI 月下载）严格去重收敛为 **82 道独立算子**；跨生态复现 **443 次（均值 5.40 库/题）**，**57/82（69.5%）** 已有大厂手写 CUDA/Triton/AscendC 核实证。
* **评得规范且无缝接华为**：100% 纯 `import torch` 在线 `golden.py`（48/82 已完成上游源码 1:1 对拍，中位 FP64 误差 `1.87e-16`），每题 **20 Public + 30 Hidden**；精度采用 **CPU FP64 + `CANN Bench` §4.4 三分区/三方比值**（本机 **82/82、1,752/1,752 PASS**），性能跑在 **昇腾 NPU 原精度** 并一键导出直连 **SEAM（82/82 加载通过）**。

---

## 快速上手（Quick Start）

```bash
git clone https://github.com/MasterSummer/ascend-sci-kernel.git
cd ascend-sci-kernel

# 1. 全量 82 题校验（纯 Torch AST + 5 件套契约 + cases.csv + CANN §4.4）
python3 scripts/verify_goldens.py --native-check

# 2. 昇腾 910B3 NPU 单题评测（官方 §4.4 三分区精度 + 默认关 HF32 + L2 flush 计时）
python3 scripts/eval_candidate.py \
  --task tasks/M1_Spectral_FFT/L3/fno_2d_spectral_conv \
  --candidate golden --device npu:0 --cases all --warmup 5 --repeat 20

# 3. 一键导出华为 CANN Bench 官方目录（直连 SEAM 82/82 加载）
python3 scripts/export_cann_bench_suite.py --out /opt/data/ask_cann_bench

# 4. 实时复验上游 32 仓库 PyPI 下载 / GitHub / OpenAlex 引用 & 本机 CPU 精度审计
python3 scripts/audit_upstream_usage.py --scope existing
python3 scripts/audit_cpu_precision_and_alignment.py --out-md docs/cpu_precision_and_alignment_audit.md
```

---

## 仓库骨架与文档导航

```text
ascend-sci-kernel/
├── docs/ask_overview.md       # ★ 唯一核心主文档（先看这里：怎么选，怎么评 + 全部补充资料索引）
├── docs/index.html            # ★ GitHub Pages 项目官网（82 算子交互浏览器）
├── docs/ask_operator_selection_slides.html  # ★ 14 页离线/在线演示 PPT
├── catalog/                   # 87 主基准总表、32 锁 SHA 仓库、8 库存算子与数据字典
├── tasks/                     # 82 道昇腾原生主线题（每题 6 件套 + 50 测例 = 4,100 测例）
├── scripts/                   # 校验、910B3 评测、SEAM 导出、验活与官网生成工具链
├── LICENSE                    # Apache License 2.0
└── CONTRIBUTING.md            # 新算子准入红线与提交流程
```

<details>
<summary><b>展开查看全部补充资料与数据报告（均已在 <code>docs/ask_overview.md</code> 中按主题引用）</b></summary>

* **权威背书**：[`docs/operator_importance_endorsement.md`](./docs/operator_importance_endorsement.md)（443 次跨库复现与 Top-25 支柱榜） · [`docs/authority_quant_summary.md`](./docs/authority_quant_summary.md)（量化总表） · [`docs/live_usage_audit_32_repos.md`](./docs/live_usage_audit_32_repos.md)（32 仓库实时验活快照）
* **精度与工程**：[`docs/cpu_precision_and_alignment_audit.md`](./docs/cpu_precision_and_alignment_audit.md)（82 题 CPU 精度与上游对齐审计） · [`tasks/README.md`](./tasks/README.md)（任务目录规范与命令）
* **设计归档**：[`docs/design_report_v2.md`](./docs/design_report_v2.md) · [`docs/evaluation_guidelines.md`](./docs/evaluation_guidelines.md) · [`docs/v1_pipeline_stage1_models.md`](./docs/v1_pipeline_stage1_models.md) · [`docs/flagship_m1_fft.md`](./docs/flagship_m1_fft.md) · [`docs/flagship_m2_pinn.md`](./docs/flagship_m2_pinn.md) · [`docs/taxonomy_v2.md`](./docs/taxonomy_v2.md) · [`docs/operator_domains_and_works.md`](./docs/operator_domains_and_works.md)

</details>

---

## 开源协议与引用（License & Citation）

本项目采用 **[Apache License 2.0](./LICENSE)** 协议开源；历史冻结基线保留在 Git Tag [`v0.1`](https://github.com/MasterSummer/ascend-sci-kernel/tree/v0.1)，当前最新完整版为 [`v1.1`](https://github.com/MasterSummer/ascend-sci-kernel/tree/v1.1)。

```bibtex
@misc{ascend_sci_kernel_2026,
  title        = {ASK (ascend-sci-kernel): An Authoritative Cross-Hardware AI for Science Kernel Benchmark Aligned with CANN Bench},
  author       = {ASK Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/MasterSummer/ascend-sci-kernel}},
  note         = {v1.1: 82 Core NPU-Native Operators, 4,100 Test Cases, 32 SHA-Pinned Flagship AI4Sci Repositories}
}
```
