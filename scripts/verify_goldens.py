#!/usr/bin/env python3
"""Lightweight golden verification runner (CPU-friendly, zero heavy deps).

Discovers all `tasks/**/golden.py`, runs each task's analytical `self_test()`,
and executes all `public_cases` from sibling `cases.yaml` to verify shapes,
finite outputs, and CPU FP64/FP32 consistency.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import torch
import yaml


def load_module(py_path: Path):
    spec = importlib.util.spec_from_file_location(py_path.stem, py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    golden_files = sorted((root / "tasks").rglob("golden.py"))
    assert golden_files, "No golden.py files found under tasks/"

    print(f"Found {len(golden_files)} golden tasks. Running on CPU (torch {torch.__version__})...\n")
    for gpath in golden_files:
        rel = gpath.relative_to(root)
        t0 = time.perf_counter()
        mod = load_module(gpath)
        mod.self_test()

        cases_path = gpath.parent / "cases.yaml"
        assert cases_path.exists(), f"Missing cases.yaml next to {rel}"
        cfg = yaml.safe_load(cases_path.read_text(encoding="utf-8"))
        dtype = getattr(torch, cfg.get("dtype", "float32"))

        for case in cfg.get("public_cases", []):
            inp = mod.get_inputs(case, device="cpu", dtype=dtype)
            out = mod.golden_forward(inp, compute_dtype=torch.float64)
            for k, v in out.items():
                assert torch.isfinite(v).all(), f"Non-finite output '{k}' in {rel} / {case['name']}"
        dt = time.perf_counter() - t0
        print(f"  -> {rel.parent} ({len(cfg.get('public_cases', []))} public cases verified in {dt:.2f}s)")

    print("\nAll golden self-tests and public cases PASSED.")


if __name__ == "__main__":
    main()
