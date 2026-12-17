#!/usr/bin/env python3
"""Comprehensive golden & CANN-Bench 5-file spec verification runner.

Validates every task under `tasks/<M_cat>/<L_lvl>/<op_name>/`:
  1. Required 5 files exist: desc.md, proto.yaml, golden.py, cases.yaml, cases.csv
  2. proto.yaml schema & signature match golden.py (`<op_name>`, `<op_name>_oracle`)
  3. golden.py AST check: zero forbidden imports (torch_npu, scipy, numpy)
  4. cases.yaml (20 Public + 30 Hidden, unique names/case_ids/uuids) <-> cases.csv sync
  5. Analytical self_test() passes
  6. Executes golden_forward (FP64) & direct CANN-Bench <op_name>() on cases,
     verifying finite contiguous outputs and CANN-Bench three-region accuracy.

Usage:
    python3 scripts/verify_goldens.py                     # fast mode on all tasks
    python3 scripts/verify_goldens.py --filter M1         # filter by path substring
    python3 scripts/verify_goldens.py --full              # run all 50 cases/task
    python3 scripts/verify_goldens.py --native-check      # also check native vs FP64 via CANN three-region
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path

import torch
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cann_precision import check_tensor_cann  # noqa: E402

META_KEYS = {"name", "case_id", "uuid", "dtype", "value_range", "seed", "note"}
FORBIDDEN_IMPORTS = {"torch_npu", "scipy", "numpy", "cupy", "triton"}


def load_module(py_path: Path):
    spec = importlib.util.spec_from_file_location(f"golden_{py_path.parent.name}", py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_pure_torch_ast(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                assert root_pkg not in FORBIDDEN_IMPORTS, f"{py_path}: forbidden import '{alias.name}'"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            assert root_pkg not in FORBIDDEN_IMPORTS, f"{py_path}: forbidden import from '{node.module}'"


def validate_proto_and_files(task_dir: Path, mod, cfg: dict) -> dict:
    for req in ("desc.md", "proto.yaml", "golden.py", "cases.yaml", "cases.csv"):
        assert (task_dir / req).is_file(), f"{task_dir}: missing required file '{req}'"

    proto_raw = yaml.safe_load((task_dir / "proto.yaml").read_text(encoding="utf-8"))
    assert isinstance(proto_raw, dict) and "operator" in proto_raw, f"{task_dir}/proto.yaml: missing 'operator'"
    op = proto_raw["operator"]
    for key in ("name", "category", "difficulty", "formula", "description", "inputs", "outputs", "schema"):
        assert key in op and op[key], f"{task_dir}/proto.yaml: missing '{key}'"

    op_name = cfg["op_name"]
    assert op_name == task_dir.name, f"{task_dir}: op_name '{op_name}' != dir name '{task_dir.name}'"
    assert op["difficulty"] == task_dir.parent.name, f"{task_dir}: proto difficulty '{op['difficulty']}' != dir '{task_dir.parent.name}'"

    # Check CANN-Bench top-level entrypoints exist and match proto inputs + attrs
    assert hasattr(mod, op_name), f"{task_dir}/golden.py: missing CANN-Bench function '{op_name}'"
    assert hasattr(mod, f"{op_name}_oracle"), f"{task_dir}/golden.py: missing oracle function '{op_name}_oracle'"
    fn = getattr(mod, op_name)
    sig_params = list(inspect.signature(fn).parameters.keys())
    expected_params = [x["name"] for x in op["inputs"]] + [x["name"] for x in (op.get("attrs") or [])]
    assert sig_params == expected_params, (
        f"{task_dir}/golden.py: signature {sig_params} != proto inputs+attrs {expected_params}"
    )
    return op


def validate_cases_schema_and_csv(task_dir: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    op_name = cfg["op_name"]
    pub = cfg.get("public_cases", [])
    hid = cfg.get("hidden_cases", [])

    assert len(pub) == 20, f"{task_dir}: expected 20 public_cases, got {len(pub)}"
    assert len(hid) == 30, f"{task_dir}: expected 30 hidden_cases, got {len(hid)}"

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

    csv_path = task_dir / "cases.csv"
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
    prod = 1
    dims = 0
    for k, v in case.items():
        if k in META_KEYS or not isinstance(v, int) or isinstance(v, bool):
            continue
        if k in {"num_hidden", "L_hid", "L_max", "order", "steps", "K", "groups"}:
            continue
        if v > 0:
            prod *= v
            dims += 1
    return prod if dims > 0 else 0


def call_proto_fn(mod, op: dict, op_name: str, inp: dict, use_oracle: bool = False):
    fn = getattr(mod, f"{op_name}_oracle" if use_oracle else op_name)
    kwargs = {}
    for item in op["inputs"]:
        t = inp[item["name"]]
        if use_oracle and t.is_floating_point():
            t = t.to(torch.float64)
        kwargs[item["name"]] = t
    for attr in op.get("attrs") or []:
        aname = attr["name"]
        if aname in inp:
            kwargs[aname] = inp[aname]
    res = fn(**kwargs)
    out_names = [o["name"] for o in op["outputs"]]
    if len(out_names) == 1:
        assert isinstance(res, torch.Tensor), f"{op_name}: expected single Tensor output"
        return {out_names[0]: res}
    assert isinstance(res, tuple) and len(res) == len(out_names), (
        f"{op_name}: expected {len(out_names)}-tuple output, got {type(res)}"
    )
    return dict(zip(out_names, res))


def run_case(mod, op: dict, op_name: str, case: dict, rel: Path, check_native: bool) -> None:
    inp = mod.get_inputs(case, device="cpu", dtype=None)
    out_fp64 = mod.golden_forward(inp, compute_dtype=torch.float64)
    for k, v in out_fp64.items():
        if v.is_floating_point():
            assert torch.isfinite(v).all(), f"Non-finite FP64 output '{k}' in {rel} / {case['name']}"
    # Also verify direct CANN-Bench entrypoint on first/checked case
    out_direct = call_proto_fn(mod, op, op_name, inp, use_oracle=False)
    for k, v in out_direct.items():
        assert v.is_contiguous(), f"Non-contiguous output '{k}' in {rel} / {case['name']}"
        if v.is_floating_point():
            assert torch.isfinite(v).all(), f"Non-finite native output '{k}' in {rel} / {case['name']}"
        if check_native:
            verdict = check_tensor_cann(
                v,
                out_fp64[k],
                cpu_native=v,
                precision_thresholds=op.get("precision_thresholds"),
            )
            assert verdict.passed, f"CANN precision check failed for {rel}/{case['name']}/{k}: {verdict}"
    del inp, out_fp64, out_direct


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ASK golden.py, proto.yaml, cases.yaml, and cases.csv")
    parser.add_argument("--filter", type=str, default="", help="Only verify tasks whose relative path contains this string")
    parser.add_argument("--full", action="store_true", help="Execute golden on ALL 50 cases per task")
    parser.add_argument("--native-check", action="store_true", help="Also verify native vs FP64 under CANN three-region rule")
    parser.add_argument("--fast-cases", type=int, default=5, help="Max public/hidden cases executed per task in fast mode")
    parser.add_argument("--fast-elem-cap", type=int, default=8_000_000, help="Element proxy cap in fast mode")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    golden_files = sorted((root / "tasks").rglob("golden.py"))
    if args.filter:
        golden_files = [p for p in golden_files if args.filter in str(p.relative_to(root))]
    assert golden_files, f"No golden.py files found (filter={args.filter!r})"

    mode = "FULL (all 50 cases/task)" if args.full else f"FAST (up to {args.fast_cases}P+{args.fast_cases}H/task)"
    print(f"Found {len(golden_files)} tasks. Mode: {mode}. CPU torch {torch.__version__}\n")

    total_pub_run = 0
    total_hid_run = 0
    t_all = time.perf_counter()

    for gpath in golden_files:
        rel = gpath.relative_to(root)
        t0 = time.perf_counter()
        check_pure_torch_ast(gpath)
        mod = load_module(gpath)
        cfg = yaml.safe_load((gpath.parent / "cases.yaml").read_text(encoding="utf-8"))
        op = validate_proto_and_files(gpath.parent, mod, cfg)
        pub, hid = validate_cases_schema_and_csv(gpath.parent, cfg)
        mod.self_test()

        op_name = cfg["op_name"]
        pub_run = 0
        hid_run = 0

        for c in pub:
            if not args.full and (pub_run >= args.fast_cases or estimate_case_elements(c) > args.fast_elem_cap):
                continue
            run_case(mod, op, op_name, c, rel, args.native_check)
            pub_run += 1

        for c in hid:
            if not args.full and (hid_run >= args.fast_cases or estimate_case_elements(c) > args.fast_elem_cap):
                continue
            run_case(mod, op, op_name, c, rel, args.native_check)
            hid_run += 1

        # Guarantee at least 1 public and 1 hidden case actually executed even if heuristic cap was tight
        if pub_run == 0:
            run_case(mod, op, op_name, pub[0], rel, args.native_check)
            pub_run = 1
        if hid_run == 0:
            run_case(mod, op, op_name, hid[0], rel, args.native_check)
            hid_run = 1

        dt = time.perf_counter() - t0
        total_pub_run += pub_run
        total_hid_run += hid_run
        print(f"  [OK] {rel.parent} | 5-file+proto+csv OK (20P+30H) | ran {pub_run}P+{hid_run}H in {dt:.2f}s")

    print(
        f"\nAll {len(golden_files)} tasks PASSED in {time.perf_counter() - t_all:.2f}s "
        f"(executed {total_pub_run} public + {total_hid_run} hidden cases)."
    )


if __name__ == "__main__":
    main()
