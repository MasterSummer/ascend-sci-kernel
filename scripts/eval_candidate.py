#!/usr/bin/env python3
"""Official ASK / CANN-Bench-compatible candidate evaluator (CPU / CUDA / Ascend NPU).

Evaluates a candidate module (or `--candidate golden` for NPU eager baseline) against
the task's CPU FP64 oracle and CPU native reference using CANN-Bench's official
three-region precision verdict (`scripts/cann_precision.py`), plus L2 cache flush
and device-event latency measurement.

Usage:
    python3 scripts/eval_candidate.py \
      --task tasks/M1_Spectral_FFT/L3/fno_2d_spectral_conv \
      --candidate golden --device npu:0 --cases public --warmup 5 --repeat 20
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import torch
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cann_precision import check_tensor_cann  # noqa: E402


def load_module(py_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "npu":
        import torch_npu  # type: ignore  # noqa: F401
        torch.npu.synchronize(device)


def time_call_ms(fn, device: torch.device, warmup: int, repeat: int, l2_flush_mb: int) -> float:
    flush_buf = None
    if l2_flush_mb > 0 and device.type in ("cuda", "npu"):
        flush_buf = torch.empty((l2_flush_mb * 1024 * 1024 // 4,), device=device, dtype=torch.float32)

    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        fn()
    sync_device(device)

    latencies_ms: list[float] = []
    for _ in range(repeat):
        if flush_buf is not None:
            flush_buf.zero_()
        sync_device(device)
        if device.type == "cuda":
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize(device)
            latencies_ms.append(float(s.elapsed_time(e)))
        elif device.type == "npu":
            s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.npu.synchronize(device)
            latencies_ms.append(float(s.elapsed_time(e)))
        else:
            t0 = time.perf_counter()
            fn()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(latencies_ms) if latencies_ms else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate candidate kernel with CANN-Bench three-region accuracy & timing")
    parser.add_argument("--task", required=True, help="Path to task directory")
    parser.add_argument("--candidate", default="golden", help="Path to candidate .py (must define candidate_forward or <op_name>), or 'golden'")
    parser.add_argument("--device", default="cpu", help="Target device (cpu / cuda:0 / npu:0)")
    parser.add_argument("--cases", choices=("public", "hidden", "all"), default="public")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--l2-flush-mb", type=int, default=256)
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument(
        "--allow-hf32",
        action="store_true",
        help="Keep Ascend NPU HF32 (10-bit mantissa) enabled for fp32 conv/matmul (disabled by default for strict fp32 accuracy)",
    )
    parser.add_argument("--json", type=str, default="", help="Optional path to save JSON report")
    args = parser.parse_args()

    if args.device.startswith("npu"):
        import torch_npu  # type: ignore  # noqa: F401
        if not args.allow_hf32:
            torch.npu.matmul.allow_hf32 = False
            torch.npu.conv.allow_hf32 = False

    device = torch.device(args.device)
    task_dir = Path(args.task).resolve()
    golden_mod = load_module(task_dir / "golden.py", "golden_mod")
    cfg = yaml.safe_load((task_dir / "cases.yaml").read_text(encoding="utf-8"))
    proto = yaml.safe_load((task_dir / "proto.yaml").read_text(encoding="utf-8"))["operator"]
    op_name = cfg["op_name"]
    prec_overrides = proto.get("precision_thresholds") or {}

    if args.candidate == "golden":
        cand_fn = lambda inp: golden_mod.golden_forward(inp, compute_dtype=None)
    else:
        cand_mod = load_module(Path(args.candidate).resolve(), "cand_mod")
        if hasattr(cand_mod, "candidate_forward"):
            cand_fn = cand_mod.candidate_forward
        elif hasattr(cand_mod, op_name):
            out_names = [o["name"] for o in proto["outputs"]]
            def _wrap(inp):
                kwargs = {x["name"]: inp[x["name"]] for x in proto["inputs"]}
                for a in proto.get("attrs") or []:
                    if a["name"] in inp:
                        kwargs[a["name"]] = inp[a["name"]]
                res = getattr(cand_mod, op_name)(**kwargs)
                return {out_names[0]: res} if len(out_names) == 1 else dict(zip(out_names, res))
            cand_fn = _wrap
        else:
            raise AttributeError(f"Candidate must define candidate_forward or {op_name}")

    cases: list[dict[str, Any]] = []
    if args.cases in ("public", "all"):
        cases.extend(cfg.get("public_cases", []))
    if args.cases in ("hidden", "all"):
        cases.extend(cfg.get("hidden_cases", []))

    results = []
    passed_cnt = 0
    for c in cases:
        rec: dict[str, Any] = {"case_id": c["case_id"], "name": c["name"], "dtype": c["dtype"], "passed": False}
        try:
            inp_cpu = golden_mod.get_inputs(c, device="cpu", dtype=None)
            gold_fp64 = golden_mod.golden_forward(inp_cpu, compute_dtype=torch.float64)
            cpu_nat = golden_mod.golden_forward(inp_cpu, compute_dtype=None)

            inp_dev = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in inp_cpu.items()
            }
            cand_out = cand_fn(inp_dev)
            sync_device(device)

            ok = True
            per_out = {}
            out_compare_map = {o["name"]: bool(o.get("compare", True)) for o in proto["outputs"]}
            for k, g64 in gold_fp64.items():
                if not out_compare_map.get(k, True):
                    per_out[k] = {"passed": True, "reason": "skipped_compare_false"}
                    continue
                v = check_tensor_cann(
                    cand_out[k],
                    g64,
                    cpu_native=cpu_nat[k],
                    precision_thresholds=prec_overrides,
                )
                per_out[k] = {"passed": v.passed, "reason": v.reason, "mere": v.mere, "mare": v.mare, "max_abs": v.max_abs}
                if not v.passed:
                    ok = False

            rec["passed"] = ok
            rec["outputs"] = per_out
            if ok:
                passed_cnt += 1
                if not args.no_perf:
                    rec["latency_ms"] = round(time_call_ms(lambda: cand_fn(inp_dev), device, args.warmup, args.repeat, args.l2_flush_mb), 4)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        results.append(rec)

    summary = {
        "op_id": cfg["op_id"],
        "op_name": op_name,
        "device": str(device),
        "cases_split": args.cases,
        "passed": passed_cnt,
        "total": len(cases),
        "results": results,
    }
    print(f"[{cfg['op_id']} {op_name}] {passed_cnt}/{len(cases)} PASSED on {device}")
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
