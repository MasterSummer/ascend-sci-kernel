# Contributing to `ascend-sci-kernel` (ASK)

We welcome contributions of new **AI for Science** operators, source-grounded golden upgrades, end-to-end profiling reports, and Ascend NPU / CUDA / Triton evaluation improvements.

## 1. Operator Inclusion Gate

Every newly proposed operator must pass **all 5 admission gates**:
1. **Real-World Provenance**: Backed by a public open-source AI4Sci repository, peer-reviewed publication, or verified GitHub Issue (pinned to a 40-char Commit SHA in `catalog/upstream_models_v1.yaml`).
2. **Real Usage Verification**: Verified via `python3 scripts/audit_upstream_usage.py` (PyPI 30-day downloads, OpenAlex citations, GitHub Issue/PR activity, permissive OSI license).
3. **Zero Redundancy**: Strictly deduplicated against Huawei `CANN Bench Season 2` generic DL ops and existing ASK tasks (`catalog/operators_v2.csv`).
4. **Pure PyTorch Online Golden**: `golden.py` must import **only `torch` / `torch.nn.functional` and Python stdlib** (zero `numpy`, `scipy`, `torch_npu`, `triton`, or offline `.pt` artifacts).
5. **Ascend NPU Compatibility**: Maximum intermediate tensor rank `<= 8D`, avoid `complex64` `BatchMatMul` (use real GEMM decomposition), and pass `CANN Bench` §4.4 three-region precision verification.

## 2. Standard 6-File Task Layout

Place each new task under `tasks/<math_category>/<L1..L5>/<op_name>/`:

```text
tasks/<math_category>/<L1..L5>/<op_name>/
├── desc.md          # Mathematical spec + standardized ASK contract block (auto-synced via scripts/update_task_specs.py)
├── proto.yaml       # Official Huawei CANN Bench operator prototype (inputs/outputs/attrs/precision_thresholds)
├── golden.py        # Pure PyTorch reference (dual interface: CANN-Bench `<op_name>`/`<op_name>_oracle` + ASK `get_inputs`/`golden_forward`/`self_test`)
├── cases.yaml       # 20 Public (orthogonal stress matrix) + 30 Hidden (wide-spectrum, unique `uuid`) = 50 cases
├── cases.csv        # 8-column flat view strictly synced to the 20 Public cases
└── provenance.yaml  # Pinned 40-char Commit SHA, exact upstream source file/symbol, license, and 1:1 FP64 max abs err (< 1e-10)
```

## 3. Mandatory Pre-PR Verification Checklist

Before submitting a Pull Request, run all 4 checks locally and ensure 100% pass:

```bash
# 1. Refresh standardized desc.md contract blocks
python3 scripts/update_task_specs.py

# 2. Verify AST pure-Torch rules, 5-file schema, cases.csv sync, self_test(), and CANN §4.4 native checks
python3 scripts/verify_goldens.py --native-check

# 3. Run full local CPU precision & upstream alignment audit
python3 scripts/audit_cpu_precision_and_alignment.py --out-md docs/cpu_precision_and_alignment_audit.md

# 4. Verify official CANN Bench suite export
python3 scripts/export_cann_bench_suite.py --out /tmp/ask_cann_check && rm -rf /tmp/ask_cann_check
```
