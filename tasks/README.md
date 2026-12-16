# `tasks/` 任务目录约定（草案，暂未定死）

未来正式落地单题时，计划采用 **“目录对齐数学范式 + 协议对齐华为 `CANN Bench` + 文档吸收 `NPUKernelBench`”** 的混合约定：

```text
tasks/
└── <math_category>/                 # 如 M1_Spectral_FFT / M2_Autodiff_PDE_PINN
    └── <cann_level>/                # L1 ~ L5
        └── <op_name>/               # 与 catalog/operators_v2.csv 中的 op_name 严格一致
            ├── api_desc.md          # 数学公式、物理约定（相位/边界条件/单位）与输入输出契约
            ├── spec.yaml            # 元信息（op_id, science_domains, dtypes, 误差容差 ULP/atol/rtol）
            ├── cases.yaml           # Public 调试测例 + Hidden 泛化测例（防过拟合与作弊）
            ├── golden.py            # 纯 PyTorch 参考实现（兼容 CPU/CUDA/torch_npu）
            └── checks.py            # 可选：物理守恒律 / 对称性 / 实现诚实度（防偷调 autograd）校验
```

> 当前阶段仍处于**算子收集与筛选期**，各数学范式子目录仅保留占位，待确认首批落地算子清单后再冻结单题 Schema 并编写自动化评测框架。
