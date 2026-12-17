#!/usr/bin/env python3
"""Export ASK tasks (`tasks/M*/L*/*`) into official Huawei CANN-Bench directory layout.

Generates:
  <out-dir>/
    tasks/
      level1/<op>/{desc.md, proto.yaml, golden.py, cases.yaml, cases.csv}
      ...
      level5/<op>/{desc.md, proto.yaml, golden.py, cases.yaml, cases.csv}
      suite_manifest.json

Each exported `cases.yaml` and `cases.csv` uses the exact official CANN-Bench
format (`operator, case_id, input_shape, dtype, attrs, value_range, note`)
so `cann-bench/scripts/run_evaluation.sh`, SEAM's `CannBenchAdapter`, and
`collect_cann_bench_golden_baselines.py` work out of the box with zero edits.

Usage:
    python3 scripts/export_cann_bench_suite.py --out /tmp/ask_cann_bench
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml


def load_module(py_path: Path):
    spec = importlib.util.spec_from_file_location(f"exp_{py_path.parent.name}", py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_lf(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def build_cann_cases(mod, proto: dict, ask_cfg: dict, include_hidden: bool = False) -> list[dict[str, Any]]:
    op_pascal = proto["name"]
    in_specs = proto["inputs"]
    attr_specs = proto.get("attrs") or []
    src_cases = list(ask_cfg.get("public_cases", []))
    if include_hidden:
        src_cases.extend(ask_cfg.get("hidden_cases", []))

    cann_cases: list[dict[str, Any]] = []
    for c in src_cases:
        inp = mod.get_inputs(c, device="cpu", dtype=None)
        shapes: list[list[int]] = []
        dtypes: list[str] = []
        vrs: list[list[float]] = []
        vr_default = [float(c["value_range"][0]), float(c["value_range"][1])]

        for spec in in_specs:
            t: torch.Tensor = inp[spec["name"]]
            shapes.append([int(d) for d in t.shape])
            dtypes.append(str(t.dtype).removeprefix("torch."))
            if t.numel() > 0 and t.is_floating_point():
                vrs.append(vr_default)
            elif t.numel() > 0:
                vrs.append([int(t.min().item()), int(t.max().item())])
            else:
                vrs.append([0.0, 0.0])

        attrs: dict[str, Any] = {}
        for a in attr_specs:
            aname = a["name"]
            if aname in inp:
                attrs[aname] = inp[aname]
            elif "default" in a:
                attrs[aname] = a["default"]

        cann_cases.append(
            {
                "operator": op_pascal,
                "case_id": int(c["case_id"]),
                "input_shape": shapes,
                "dtype": dtypes,
                "attrs": attrs,
                "value_range": vrs,
                "note": str(c.get("note") or c["name"]),
            }
        )
        del inp
    return cann_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ASK tasks to official CANN-Bench suite layout")
    parser.add_argument("--out", required=True, help="Output directory (will contain tasks/level1..5)")
    parser.add_argument("--include-hidden", action="store_true", help="Include 30 hidden cases after 20 public cases")
    parser.add_argument("--filter", type=str, default="", help="Optional path substring filter")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_tasks = Path(args.out).resolve() / "tasks"
    if out_tasks.exists():
        shutil.rmtree(out_tasks)
    out_tasks.mkdir(parents=True, exist_ok=True)

    task_dirs = sorted(p.parent for p in (root / "tasks").rglob("proto.yaml"))
    if args.filter:
        task_dirs = [d for d in task_dirs if args.filter in str(d.relative_to(root))]
    assert task_dirs, "No tasks with proto.yaml found"

    manifest_ops: list[dict[str, Any]] = []
    for tdir in task_dirs:
        proto_raw = yaml.safe_load((tdir / "proto.yaml").read_text(encoding="utf-8"))
        proto = proto_raw["operator"]
        ask_cfg = yaml.safe_load((tdir / "cases.yaml").read_text(encoding="utf-8"))
        lvl_num = proto["difficulty"].lstrip("Ll")
        lvl_dir = f"level{lvl_num}"
        op_dir = tdir.name

        dst = out_tasks / lvl_dir / op_dir
        dst.mkdir(parents=True, exist_ok=True)

        shutil.copy2(tdir / "desc.md", dst / "desc.md")
        shutil.copy2(tdir / "proto.yaml", dst / "proto.yaml")
        shutil.copy2(tdir / "golden.py", dst / "golden.py")

        mod = load_module(tdir / "golden.py")
        cann_cases = build_cann_cases(mod, proto, ask_cfg, include_hidden=args.include_hidden)

        (dst / "cases.yaml").write_text(
            yaml.safe_dump({"cases": cann_cases}, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        with (dst / "cases.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["operator", "case_id", "input_shape", "dtype", "attrs", "value_range", "note"])
            for cc in cann_cases:
                w.writerow([
                    cc["operator"],
                    cc["case_id"],
                    json.dumps(cc["input_shape"]),
                    json.dumps(cc["dtype"]),
                    json.dumps(cc["attrs"], sort_keys=True),
                    json.dumps(cc["value_range"]),
                    cc["note"],
                ])

        files_sha = {
            fname: sha256_lf(dst / fname)
            for fname in ("desc.md", "proto.yaml", "golden.py", "cases.yaml", "cases.csv")
        }
        manifest_ops.append(
            {
                "op_id": ask_cfg["op_id"],
                "math_category": tdir.parts[-3],
                "level": lvl_dir,
                "operator": op_dir,
                "pascal_name": proto["name"],
                "num_cases": len(cann_cases),
                "files_sha256": files_sha,
            }
        )

    manifest = {
        "suite": "ascend-sci-kernel",
        "short_name": "ASK",
        "files_sha256_policy": "utf8_text_crlf_to_lf",
        "total_operators": len(manifest_ops),
        "operators": manifest_ops,
    }
    (out_tasks / "suite_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Exported {len(manifest_ops)} operators to {out_tasks} (suite_manifest.json written).")


if __name__ == "__main__":
    main()
