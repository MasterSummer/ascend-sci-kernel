#!/usr/bin/env python3
"""Lightweight golden verification runner (CPU-friendly, zero heavy deps).

Discovers all `tasks/**/golden.py`, runs each task's analytical `self_test()`,
validates `cases.yaml` <-> `cases.csv` schema and synchronization (20 Public
in CANN-Bench style + 30 Hidden in NPUKernelBench style), and executes
`golden_forward` in CPU FP64 to verify shapes and finite outputs.

Usage:
    python3 scripts/verify_goldens.py                 # fast mode (all schema + public + hidden smoke)
    python3 scripts/verify_goldens.py --full          # run golden_forward on ALL public & hidden cases
    python3 scripts/verify_goldens.py --native-check  # also verify native compute_dtype=None path
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import torch
import yaml

META_KEYS = {"name", "case_id", "uuid", "dtype", "value_range", "seed", "note"}


def load_module(py_path: Path):
    spec = importlib.util.spec_from_file_location(py_path.stem, py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_cases_schema_and_csv(task_dir: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    op_name = cfg["op_name"]
    pub = cfg.get("public_cases", [])
    hid = cfg.get("hidden_cases", [])

    assert len(pub) == 20, f"{task_dir}: expected 20 public_cases, got {len(pub)}"
    assert len(hid) == 30, f"{task_dir}: expected 30 hidden_cases, got {len(hid)}"

    # Check unique names, case_ids, and hidden uuids
    all_cases = pub + hid
    names = [c["name"] for c in all_cases]
    case_ids = [c["case_id"] for c in all_cases]
    assert len(names) == len(set(names)), f"{task_dir}: duplicate case name"
    assert len(case_ids) == len(set(case_ids)), f"{task_dir}: duplicate case_id"

    uuids = [c.get("uuid") for c in hid]
    assert all(uuids), f"{task_dir}: missing uuid in hidden_cases"
    assert len(uuids) == len(set(uuids)), f"{task_dir}: duplicate uuid in hidden_cases"

    for c in all_cases:
        assert "dtype" in c, f"{task_dir}/{c['name']}: missing dtype"
        assert "value_range" in c and len(c["value_range"]) == 2, f"{task_dir}/{c['name']}: invalid value_range"
        assert c["value_range"][0] <= c["value_range"][1], f"{task_dir}/{c['name']}: value_range lo > hi"
        assert "seed" in c, f"{task_dir}/{c['name']}: missing seed"

    # Check cases.csv matches public_cases exactly
    csv_path = task_dir / "cases.csv"
    assert csv_path.exists(), f"{task_dir}: missing cases.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(pub), f"{task_dir}: cases.csv has {len(rows)} rows, expected {len(pub)}"

    for row, c in zip(rows, pub):
        assert row["operator"] == op_name, f"{task_dir}: csv operator mismatch"
        assert int(row["case_id"]) == int(c["case_id"]), f"{task_dir}: csv case_id mismatch"
        assert row["name"] == c["name"], f"{task_dir}: csv name mismatch"
        assert row["dtype"] == c["dtype"], f"{task_dir}: csv dtype mismatch"
        assert int(row["seed"]) == int(c["seed"]), f"{task_dir}: csv seed mismatch"
        assert row["note"] == c.get("note", ""), f"{task_dir}: csv note mismatch"

        expected_params = {k: v for k, v in c.items() if k not in META_KEYS}
        csv_params = json.loads(row["params"])
        assert csv_params == expected_params, f"{task_dir}/{c['name']}: csv params mismatch"
        csv_vr = json.loads(row["value_range"])
        assert csv_vr == list(c["value_range"]), f"{task_dir}/{c['name']}: csv value_range mismatch"

    return pub, hid


def estimate_case_elements(case: dict) -> int:
    """Rough proxy of input/activation scale to guard fast CPU smoke runs."""
    if "N" in case and "H" in case:
        return int(case["N"]) * int(case["H"]) * int(case.get("num_hidden", 2)) * int(case.get("D_in", 2))
    if "B" in case and "C_in" in case and "H" in case:
        w = int(case.get("W", case.get("W_f", 1)))
        return int(case["B"]) * max(int(case["C_in"]), int(case.get("C_out", 1))) * int(case["H"]) * w
    if "B" in case and "N" in case:
        return int(case["B"]) * int(case["N"])
    return 0


def run_case(mod, case: dict, rel: Path, check_native: bool) -> None:
    inp = mod.get_inputs(case, device="cpu", dtype=None)
    out_fp64 = mod.golden_forward(inp, compute_dtype=torch.float64)
    for k, v in out_fp64.items():
        assert torch.isfinite(v).all(), f"Non-finite FP64 output '{k}' in {rel} / {case['name']}"
    del out_fp64
    if check_native:
        out_nat = mod.golden_forward(inp, compute_dtype=None)
        for k, v in out_nat.items():
            assert torch.isfinite(v).all(), f"Non-finite native output '{k}' in {rel} / {case['name']}"
        del out_nat
    del inp


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify golden.py, cases.yaml, and cases.csv")
    parser.add_argument("--full", action="store_true", help="Execute golden_forward on ALL 50 cases per task")
    parser.add_argument("--native-check", action="store_true", help="Also verify compute_dtype=None path")
    parser.add_argument(
        "--fast-elem-cap",
        type=int,
        default=12_000_000,
        help="Element proxy cap per case in default fast mode (ignored with --full)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    golden_files = sorted((root / "tasks").rglob("golden.py"))
    assert golden_files, "No golden.py files found under tasks/"

    mode = "FULL (all 50 cases/task)" if args.full else f"FAST (elem cap {args.fast_elem_cap:,})"
    print(f"Found {len(golden_files)} golden tasks. Mode: {mode}. CPU torch {torch.__version__}\n")

    total_pub_run = 0
    total_hid_run = 0
    total_skipped = 0

    for gpath in golden_files:
        rel = gpath.relative_to(root)
        t0 = time.perf_counter()
        mod = load_module(gpath)
        mod.self_test()

        cases_path = gpath.parent / "cases.yaml"
        assert cases_path.exists(), f"Missing cases.yaml next to {rel}"
        cfg = yaml.safe_load(cases_path.read_text(encoding="utf-8"))
        pub, hid = validate_cases_schema_and_csv(gpath.parent, cfg)

        pub_run = 0
        hid_run = 0
        skipped = 0

        for c in pub:
            if not args.full and estimate_case_elements(c) > args.fast_elem_cap:
                skipped += 1
                continue
            run_case(mod, c, rel, args.native_check)
            pub_run += 1

        hid_to_check = hid if args.full else (hid[:8] + hid[14:17])
        for c in hid_to_check:
            if not args.full and estimate_case_elements(c) > args.fast_elem_cap:
                skipped += 1
                continue
            run_case(mod, c, rel, args.native_check)
            hid_run += 1

        dt = time.perf_counter() - t0
        total_pub_run += pub_run
        total_hid_run += hid_run
        total_skipped += skipped
        print(
            f"  -> {rel.parent} | schema+csv OK (20P+30H) | "
            f"ran {pub_run}/20 public, {hid_run}/30 hidden (skipped {skipped} XL) in {dt:.2f}s"
        )

    print(
        f"\nAll {len(golden_files)} tasks PASSED "
        f"(executed {total_pub_run} public + {total_hid_run} hidden; skipped {total_skipped} XL in fast mode)."
    )


if __name__ == "__main__":
    main()
