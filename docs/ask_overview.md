# `ascend-sci-kernel`（ASK）核心主文档：怎么选，怎么评

> **定位**：面向 **AI for Science (AI4Sci)** 的跨硬件（CUDA / Triton $\rightarrow$ 华为昇腾 NPU）底层算子评测基准，深度对齐 **华为官方 `CANN Bench`** 与 **SEAM**，补齐官方基准在科学计算领域的空白。  
> **当前规模（`v1.1`）**：**82 道昇腾原生主线算子**（`Core_NPU_Native`，共 **4,100 测例**）+ **5 道 FP64 拓展暂缓** = **87 道纯 PyTorch 主基准**；另 8 道仅含 C/C++/CUDA 库算子归档库存。  
> **阅读说明**：本文是全库唯一主文档，只讲清最核心的两个问题——**「算子怎么选出来的」**和**「算子怎么评」**；所有大表、逐题明细与实验审计均作为补充资料按需点击查看。

---

## 一、怎么选（算子遴选、去重、背书与分类）

### 1. 筛选与收敛逻辑：从 250+ 候选到 82 道无水分主线

选算子严守三条底线：**不与通用 DL 重复、不靠拆尺寸注水、不收无纯 PyTorch 参考的闭源库**。

1. **剔除通用 DL 与拆题水分**：凡华为 `CANN Bench Season 2`（60 题）已覆盖的通用算子（`MatMul`、`Softmax`、`SwiGLU`、`LayerNorm`、`Conv2D` 等）一律剔除；像 `SciKernelBench` 按 1D/2D/3D 与小/中/大尺寸拆出的 144 题，全部收口为**规范算子 + `cases.yaml` 多尺寸测例**。
2. **纯 PyTorch 兼容性红线**：为 100% 兼容 `CANN Bench` 在线 `fp64_cpu` 评测，仅含 C/C++/CUDA/Fortran 库而无纯 PyTorch 实现的 8 道算子归档至库存（[`operators_backlog_non_pytorch.csv`](../catalog/operators_backlog_non_pytorch.csv)），不列入主基准。
3. **昇腾精度分轨**：强依赖 FP64 双精度的 5 道算子标为 `Extended_FP64_Deferred` 暂缓；其余 **82 道**全部原生适配昇腾 FP32 / BF16 / FP16 并完成全套落地。

> 详细五条准入硬门槛、竞品查重审计与多源归并细则见补充文档：[`design_report_v2.md`](./design_report_v2.md)

### 2. 权威性怎么保证？（为什么这 82 题重要且真有人用）

ASK 经历了从 `v0.1`（广度×精度双漏斗快速建框）到 `v1.1`（业界四步流水线 + 源码级 1:1 对拍）的演进，用四组硬指标保证入选算子的权威性：

* **跨库高频复现（不是单一冷门模型）**：82 道算子在独立开源库/顶刊模型/基准中累计复现 **443 次**（均值 **5.40 个独立库/题**，**97.6%** 在 $\ge 4$ 个项目中复现，最高如 `triangle_self_attention` 横跨 11 个库）。
  * 👉 完整 Top-25 支柱榜与全 82 题复现明细见：[`operator_importance_endorsement.md`](./operator_importance_endorsement.md)
* **大厂真金白银手写过定制核**：**57 / 82（69.5%）** 已有 NVIDIA（`cuEquivariance`/`torch-harmonics`/`cuFFT`/`Warp`）、Microsoft（`DeepSpeed4Science`）、OpenMM、`Deepwave`、`TorchANI` 或华为等手写 CUDA/Triton/AscendC 核，且直连 14 个真实 GitHub Issue（如 `Ascend/pytorch#52/#85/#194`、`fairchem#2305`、`neuraloperator#726`）。
* **反“刷 Star 玩具库”实测验活**：锁定 **32 个权威开源仓库（69,884★）**，仅 12 篇代表作 OpenAlex 实测引用超 **15.27 万次**，核心包 PyPI 近 30 天真实下载超 **350 万次**（如 `torchsde` 196 万、`torchdiffeq` 96.8 万、`e3nn` 65.2 万、`nnUNet` 23.4 万、`MACE` 17.5 万、`Deepwave` 3.1 万）。
  * 👉 量化汇总表见：[`authority_quant_summary.md`](./authority_quant_summary.md) ｜ 32 仓库实时验活快照见：[`live_usage_audit_32_repos.md`](./live_usage_audit_32_repos.md)
* **源码级血统留痕**：**48 / 82（58.5%）** 核心算子已直接按锁定 40 位 Commit SHA 的上游真实 `.py` 逐行抽离，并附 `provenance.yaml` 验证 FP64 1:1 误差（中位数 **`1.87e-16`**，最大 `2.76e-12`）。
  * 👉 32 仓库 SHA 清单见：[`catalog/upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml) ｜ 两代选型演进 PPT 见：[`ask_operator_selection_slides.html`](./ask_operator_selection_slides.html)

### 3. 算子怎么分类？正交三维「T 型架构」

按学科建目录会导致 FFT、自动微分在多个学科打架，因此采用 **数学范式主目录（单选）× 科学域多标签 × 硬件难度分级（L1–L5）**：

* **横向主目录（5 大主线范式，82 题）**：
  * `M1_Spectral_FFT` ★旗舰（18 题）：FFT、FNO、SHT、NUFFT、Radon CT、STFT、PME
  * `M2_Autodiff_PDE_PINN` ★旗舰（21 题）：高阶自动微分、PDE 残差、DeepONet、KAN、Forward Laplacian、ODE/SDE
  * `M3_Equivariant_Tensor`（13 题）：球谐、Wigner-D、CG 张量积、MACE、AEV、EGNN、$SO(3)/SE(3)$ 李群、UMA MOLE
  * `M4_HighDim_SciAttention`（15 题）：AF2/AF3 三角更新/注意力/IPA、盘古/Aurora 3D 窗口、Transolver、Enformer、Hyena、球面 S2 注意力
  * `M5_Mesh_Particle_Sparse`（15 题）：Deepwave 地震波 FDTD+PML、DFT-D3、单细胞 ZINB、Sinkhorn OT、nnU-Net 3D、分块 GNO、LBM、CSR 聚合
* **纵向难度等级（严格对齐华为 `CANN Bench` 硬件单元）**：
  * **L1**（4 题）纯 Vector 单原语 $\rightarrow$ **L2**（10 题）纯 Vector 复合（严禁 Cube）$\rightarrow$ **L3**（40 题）Cube+Vector 混合/复杂 Tiling $\rightarrow$ **L4**（23 题）单 Kernel 深度融合流水 $\rightarrow$ **L5**（5 题）有状态递推/动态稀疏/多阶段强耦合。

> 完整 87 题总表见：[`catalog/operators_v2.csv`](../catalog/operators_v2.csv) ｜ 交互式筛选浏览见：[`docs/index.html`](./index.html)

---

## 二、怎么评（测例设计、金标准、精度与性能双轨协议）

每道题均采用与华为 `CANN Bench` / SEAM 100% 兼容的标准文件结构（`desc.md`, `proto.yaml`, `golden.py`, `cases.yaml`, `cases.csv` + 可选 `provenance.yaml`）。

### 1. Case（测例）怎么定？
每道算子固定 **50 条测例 = 20 Public + 30 Hidden**（全库共 **4,100 测例**），文件只描述输入几何、精度、数值域与随机种子，**绝不写入硬件耗时或 HAP 锚点**（与芯片彻底解耦）：
* **20 条 Public（对标华为 `CANN Bench`）**：四维正交压力矩阵——5 条 S→XL 对齐梯度 + 5 条质数/$2^k\pm 1$/真实科学网格非对齐 + 5 条极端 `value_range`（极小/非对称/全零/宽动态）+ 5 条多精度与属性组合；同步维护 `cases.csv`。
* **30 条 Hidden（对标 `NPUKernelBench`）**：由轻到重（light-to-heavy）宽谱排布并附全局唯一 `uuid`，防止 Agent 过拟合公开尺寸或硬编码 shape。

### 2. Golden（金标准）怎么来？
* **零外部依赖纯 PyTorch**：`golden.py` 严禁引入 `numpy` / `scipy` / `torch_npu` / `triton` / 离线 `.pt`，同时暴露华为 `CANN Bench` 接口（`<op_name>` / `<op_name>_oracle`）与 ASK 接口（`get_inputs` / `golden_forward` / `self_test`）。
* **昇腾 910B3 硬约束**：全链路中间张量秩严格 $\le 8\text{D}$、规避 `DT_COMPLEX64` `aclnnBatchMatMul`（拆分为实数 GEMM）。

### 3. 精度怎么评？（CPU FP64 真值 + `CANN Bench` §4.4 三分区）
* **为什么真值跑在 CPU FP64**：与华为 `CANN Bench` 默认策略（`fp64_cpu`）一致，避免参考代码本身在低精度 NPU 下溢出算歪，同时天然支持隐藏测例和防作弊随机输入现场重算。
* **官方 §4.4 三分区 + 三方比值判定**（[`scripts/cann_precision.py`](../scripts/cann_precision.py)）：
  1. **Screen 1 快速通道**：全张量 $\text{MERE} < \tau$ 且 $\text{MARE} < 10\tau$（默认 `FP32: 1.22e-4`、`FP16: 9.77e-4`、`BF16: 7.81e-3`）直接通过；
  2. **Screen 2 三分区回退**：正常区触发三方比值（`MERE_NPU / MERE_CPU <= 1.5` 且 `MARE_NPU / MARE_CPU <= 5.0`）；小值区与相消区要求异常点数比值 $\le 2$；支持 `proto.yaml` 中对非唯一并列索引标记 `compare: false`；
  3. **昇腾 910B3 精度守门**：[`scripts/eval_candidate.py`](../scripts/eval_candidate.py) 在 NPU 上**默认关闭 HF32**（`--allow-hf32` 可选），消除 10-bit 尾数引起的假性误差。
* **本机基准验证**：全部 **82 / 82 题（1,752 / 1,752 测例）** 已通过本机 CPU §4.4 精度与 `self_test()` 审计。
  * 👉 逐题实测误差与 4 题三方比值根因剖析见：[`cpu_precision_and_alignment_audit.md`](./cpu_precision_and_alignment_audit.md)

### 4. 性能怎么评？（NPU 同精度基线 + HAP + 防作弊）
* **速度基线跑在昇腾 NPU 原精度**：将同一份 PyTorch 参考代码放到 **昇腾 NPU 原精度**（`compute_dtype=None`）做 L2 Cache 清空 + NPU Event 精确计时作为基线（绝不拿 NPU 与 CPU 比速度），性能评分对标华为 `CANN Bench` **HAP（硬件锚定性能）**。
* **一键接入 SEAM**：通过 [`scripts/export_cann_bench_suite.py`](../scripts/export_cann_bench_suite.py) 导出标准 `level1..5` 目录与 `suite_manifest.json`，已实测被 SEAM `CannBenchAdapter` **82 / 82（1,640 Public Cases）**无缝加载。
* **AI4Sci 防作弊红线**：M1 底层 FFT 题禁止直接透传 `torch.fft` / `aclnnFft`；M2 PINN 微分题遵循 `SciKernelBench` 诚实度检查，禁止回退 `torch.autograd.grad` 偷懒。

> 详细评测流程、评分权重与扩展建议见补充文档：[`evaluation_guidelines.md`](./evaluation_guidelines.md) ｜ 单题契约与运行命令见：[`tasks/README.md`](../tasks/README.md)

---

## 三、补充资料索引（按需查阅）

| 类别 | 补充文档 / 工具 | 核心内容 |
| :--- | :--- | :--- |
| **交互与演示** | [`docs/index.html`](./index.html) / [在线官网](https://mastersummer.github.io/ascend-sci-kernel/) | 82 算子交互式筛选浏览器 + 核心指标看板 + BibTeX |
| | [`ask_operator_selection_slides.html`](./ask_operator_selection_slides.html) | 14 页离线 HTML PPT（v0.1 → v1.1 选型演进与评审答辩） |
| **权威背书数据** | [`operator_importance_endorsement.md`](./operator_importance_endorsement.md) | 443 次跨库复现统计、Top-25 支柱榜、57/82 大厂手写核实证 |
| | [`authority_quant_summary.md`](./authority_quant_summary.md) | 筛选漏斗、顶刊/OpenAlex 15.2 万引用与 PyPI 下载汇总表 |
| | [`live_usage_audit_32_repos.md`](./live_usage_audit_32_repos.md) | 32 个锁 SHA 上游仓库实时验活原始快照（可由 `audit_upstream_usage.py` 复现） |
| **精度与工程验证** | [`cpu_precision_and_alignment_audit.md`](./cpu_precision_and_alignment_audit.md) | 全量 82 题本机 CPU 精度（1,752/1,752）与 48 题上游 1:1 误差明细 |
| | [`tasks/README.md`](../tasks/README.md) / [`CONTRIBUTING.md`](../CONTRIBUTING.md) | 6 件套目录规范、910B3 评测/SEAM 导出命令与新题准入流程 |
| **深度设计归档** | [`design_report_v2.md`](./design_report_v2.md) / [`evaluation_guidelines.md`](./evaluation_guidelines.md) | 早期竞品调研、5 条准入硬门槛、查重归并细则与评测协议建议 |
| | [`flagship_m1_fft.md`](./flagship_m1_fft.md) / [`flagship_m2_pinn.md`](./flagship_m2_pinn.md) / [`taxonomy_v2.md`](./taxonomy_v2.md) | 双旗舰主线（FFT & PINN）技术拆解与分类/合入路线图 |
| **机器可读总表** | [`catalog/operators_v2.csv`](../catalog/operators_v2.csv) / [`upstream_models_v1.yaml`](../catalog/upstream_models_v1.yaml) | 87 主基准算子总表、32 锁 SHA 仓库、8 库存算子与 v1.1 候选元数据 |
