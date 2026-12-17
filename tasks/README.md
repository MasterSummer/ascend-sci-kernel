# `tasks/` 任务目录约定

本目录采用 **“目录对齐数学范式 + Public 测例对标华为 `CANN Bench` + Hidden 测例对标华为 `NPUKernelBench`”** 的混合结构，且不与特定评测执行框架强绑定（评分规则仅作为建议记录于 [`docs/evaluation_guidelines.md`](../docs/evaluation_guidelines.md)）。

```text
tasks/
└── <math_category>/                 # 如 M1_Spectral_FFT / M2_Autodiff_PDE_PINN
    └── <cann_level>/                # L1 ~ L5
        └── <op_name>/               # 与 catalog/operators_v2.csv 中的 op_name 严格一致
            ├── api_desc.md          # 数学公式、物理约定（相位/边界条件/单位）与输入输出契约
            ├── spec.yaml            # 元信息（op_id, science_domains, dtypes, 误差容差 atol/rtol）
            ├── cases.yaml           # 20 Public（CANN Bench 正交矩阵）+ 30 Hidden（NPUKernelBench 宽谱泛化）= 50 例
            ├── cases.csv            # 与 cases.yaml 中 20 条 public_cases 严格同步的扁平表格视图
            ├── golden.py            # 纯 PyTorch 参考实现（Host CPU FP64 真值，兼容 CPU/CUDA/torch_npu）
            └── checks.py            # 可选：物理守恒律 / 对称性 / 实现诚实度校验
```

## 当前已落地的 6 道种子题（共 300 条测例：120 Public + 180 Hidden）

| 数学范式 | 级别 | 算子名 (`op_name`) | `op_id` | 测例规模 |
| :--- | :---: | :--- | :--- | :---: |
| `M1_Spectral_FFT` | L2 | `batched_fft_1d_mixed_radix` | `M1-L2-01` | 20 Public + 30 Hidden |
| `M1_Spectral_FFT` | L3 | `fno_2d_spectral_conv` | `M1-L3-04` | 20 Public + 30 Hidden |
| `M1_Spectral_FFT` | L3 | `complex_spectral_trunc_mul` | `M1-L3-08` | 20 Public + 30 Hidden |
| `M2_Autodiff_PDE_PINN` | L1 | `pinn_activation_deriv_fused` | `M2-L1-01` | 20 Public + 30 Hidden |
| `M2_Autodiff_PDE_PINN` | L3 | `batched_laplacian_autodiff` | `M2-L3-01` | 20 Public + 30 Hidden |
| `M2_Autodiff_PDE_PINN` | L3 | `time_dependent_burgers_heat_residual` | `M2-L3-07` | 20 Public + 30 Hidden |

## 本地 Golden 与测例一致性校验

```bash
# 快速校验（全部 6 题 self_test + 20P/30H schema 与 cases.csv 一致性 + 非 XL 测例运行）
python3 scripts/verify_goldens.py

# 全量校验（在 CPU 上执行全部 300 条 Public + Hidden 测例）
python3 scripts/verify_goldens.py --full
```

> 其余数学范式子目录（`M3`–`M6`）目前保留占位，待首批旗舰主线算子在 Ascend NPU 端完成闭环验证后逐步扩展；主基准 `catalog/operators_v2.csv` 共 69 题全部具备纯 PyTorch 上游实现（64 题 `Core_NPU_Native` + 5 题 `Extended_FP64_Deferred` 暂缓），另 10 题仅含 C/C++/CUDA 库的算子已移入库存 `catalog/operators_backlog_non_pytorch.csv`，不列入主基准。
