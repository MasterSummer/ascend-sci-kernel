# `tasks/` 任务目录约定（已落地全部 82 道昇腾原生主线题）

本目录采用 **“数学范式主目录 + 华为 `CANN Bench` 标准 5 件套 + 双轨 50 测例（20 Public + 30 Hidden）”** 规范，全线 **82 道 `Core_NPU_Native` 主线算子**（共 **4,100 条测例：1,640 Public + 2,460 Hidden**）均已落地并 100% 通过纯 PyTorch CPU FP64、原精度三分区校验及 **SEAM `CannBenchAdapter`** 导出实测。

```text
tasks/
└── <math_category>/                 # M1_Spectral_FFT ~ M5_Mesh_Particle_Sparse
    └── <cann_level>/                # L1 ~ L5（严格对齐 CANN Bench 硬件计算单元口径）
        └── <op_name>/               # 与 catalog/operators_v2.csv 中的 op_name 严格一致
            ├── desc.md              # 数学公式、物理约定（相位/边界条件/单位）与输入输出契约
            ├── proto.yaml           # 华为 CANN Bench 标准算子原型（name, category, difficulty, inputs/outputs/attrs, schema）
            ├── golden.py            # 零外部依赖纯 PyTorch 参考实现（双入口：CANN-Bench `<op_name>`/`<op_name>_oracle` + ASK `get_inputs`/`golden_forward`/`self_test`）
            ├── cases.yaml           # 20 Public（CANN Bench 正交压力矩阵）+ 30 Hidden（NPUKernelBench 宽谱泛化）= 50 例
            ├── cases.csv            # 与 cases.yaml 中 20 条 public_cases 严格同步的扁平表格视图
            └── provenance.yaml      # [v1.0/v1.1 源码对齐 48 题] 上游仓库、40 位 Commit SHA、真实源码路径/行号与 FP64 1:1 对拍误差记录
```

## 已落地主线题规模统计（82 / 82 `Core_NPU_Native` 完成；48 / 82 完成源码 1:1 对拍）

| 数学范式 (`math_category`) | L1 | L2 | L3 | L4 | L5 | 主线完成数 | 源码 `provenance.yaml` | 测例总数 (20P+30H) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`M1_Spectral_FFT`** ★旗舰 1 | 0 | 2 | 10 | 5 | 1 | **18** | **9** (50.0%) | 900 |
| **`M2_Autodiff_PDE_PINN`** ★旗舰 2 | 1 | 0 | 12 | 5 | 3 | **21** | **12** (57.1%) | 1,050 |
| **`M3_Equivariant_Tensor`** | 1 | 2 | 4 | 5 | 1 | **13** | **8** (61.5%) | 650 |
| **`M4_HighDim_SciAttention`** | 0 | 1 | 7 | 7 | 0 | **15** | **11** (73.3%) | 750 |
| **`M5_Mesh_Particle_Sparse`** | 2 | 5 | 7 | 1 | 0 | **15** | **8** (53.3%) | 750 |
| **合计（全部昇腾原生主线）** | **4** | **10** | **40** | **23** | **5** | **82** | **48 (58.5%)** | **4,100** |

> 注：`catalog/operators_v2.csv` 中另保留 **5 道强依赖 FP64 拓展题**（`Extended_FP64_Deferred`）当前暂缓落地；仅含 C/C++/CUDA 上游库的 **8 道算子** 归档至 `catalog/operators_backlog_non_pytorch.csv`（原库存中的 `NUFFT` 与 `DFT-D3` 已分别通过 `torchkbnufft` 与 `tad-dftd3` 纯 Torch 升级回主基准）。

## 常用校验、评测与 `CANN Bench` / `SEAM` 导出命令

```bash
# 1. 全量 64 题快速校验（5 件套、proto 签名、AST 纯 Torch、self_test、20P+30H 与 CANN 三分区原精度）
python3 scripts/verify_goldens.py --native-check

# 2. 单题在 Ascend 910B3 NPU 上执行官方三分区精度 + L2 flush 时延评测
python3 scripts/eval_candidate.py \
  --task tasks/M1_Spectral_FFT/L3/fno_2d_spectral_conv \
  --candidate golden --device npu:0 --cases all --warmup 5 --repeat 20

# 3. 一键导出为华为 CANN Bench 官方目录结构（tasks/level1..5 + suite_manifest.json）
#    导出后可直接喂给 SEAM (--benchmark cann_bench) 与 collect_cann_bench_golden_baselines.py
python3 scripts/export_cann_bench_suite.py --out /opt/data/ask_cann_bench
```
