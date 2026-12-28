#!/usr/bin/env python3
"""Standardize and enrich every task's `desc.md` across all implemented ASK tasks.

Idempotently appends/updates a structured section (`<!-- ASK_STANDARD_SPEC_START -->` ...
`<!-- ASK_STANDARD_SPEC_END -->`) in every `tasks/M*/L*/*/desc.md`, preserving all
hand-written mathematical definitions above it while guaranteeing every task documents:
  1. Authoritative Background & Provenance (Track, upstream repo/paper/issue, live
     OpenAlex citations, PyPI 30-day downloads, GitHub Stars, Issues/PRs, LastPush, License)
  2. Pure PyTorch Contract & Ascend NPU Constraints (zero 3rd-party deps, dual entrypoints,
     <=8D rank, no complex64 matmul, anti-cheat rules)
  3. Candidate Operator Functional Contract & Huawei CANN Bench §4.4 Three-Region Precision Spec
     (auto-synced from `proto.yaml`, including `compare: false` and custom `precision_thresholds`)

Usage:
    python3 scripts/update_task_specs.py --audit-json /path/to/live_audit_32_repos.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
START_MARKER = "<!-- ASK_STANDARD_SPEC_START -->"
END_MARKER = "<!-- ASK_STANDARD_SPEC_END -->"


def load_upstream_maps(audit_json_path: Path | None) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    up = yaml.safe_load((ROOT / "catalog" / "upstream_models_v1.yaml").read_text(encoding="utf-8"))
    by_op: dict[str, dict] = {}
    by_repo: dict[str, dict] = {}
    for m in up.get("models", []):
        by_repo[m["repo"].lower()] = m
        for entry in m.get("mapped_ask_ops", []):
            # Format: "M1-L3-04:fno_2d_spectral_conv"
            if ":" in entry:
                _, op_name = entry.split(":", 1)
                by_op.setdefault(op_name.strip(), m)

    audit_by_repo: dict[str, dict] = {}
    if audit_json_path and audit_json_path.exists():
        for rec in json.loads(audit_json_path.read_text(encoding="utf-8")):
            audit_by_repo[rec["repo"].lower()] = rec

    return by_op, by_repo, audit_by_repo


def _fmt_int(val: Any) -> str:
    if val is None:
        return "—"
    try:
        return f"{int(val):,}"
    except Exception:
        return str(val)


def build_standard_block(
    tdir: Path,
    cat_row: dict[str, str],
    proto: dict[str, Any],
    cases_cfg: dict[str, Any],
    prov: dict[str, Any] | None,
    up_model: dict[str, Any] | None,
    audit_rec: dict[str, Any] | None,
) -> str:
    op_id = cat_row["op_id"]
    op_name = cat_row["op_name"]
    math_cat = cat_row["math_category"]
    track = cat_row["track"]
    level = cat_row["cann_level"]
    priority = cat_row["priority"]
    ascend_batch = cat_row["ascend_batch"]
    sci_domains = cat_row["science_domains"]
    ms_suites = cat_row["mindscience_suites"]
    dtypes = cat_row["dtypes"]
    compute_pattern = cat_row["compute_pattern"]
    grad_req = cat_row["grad_requirement"]
    source_models = cat_row["source_models"]
    landmark = cat_row["landmark_work"]
    ref_libs = cat_row["reference_libs_issues"]
    rationale = cat_row["selection_rationale"]

    n_pub = len(cases_cfg.get("public_cases", []))
    n_hid = len(cases_cfg.get("hidden_cases", []))

    # Anti-cheat rule tailored by math paradigm
    if math_cat == "M1_Spectral_FFT":
        anti_cheat = (
            "底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），"
            "必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。"
        )
    elif math_cat == "M2_Autodiff_PDE_PINN":
        anti_cheat = (
            "微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；"
            "禁止硬编码 case shape 或读取 `golden.py`。"
        )
    else:
        anti_cheat = (
            "候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。"
        )

    # Provenance & live usage metrics
    repo_str = "—"
    sha_str = "—"
    src_file_str = "—"
    symbol_str = "—"
    lic_str = "—"
    err_str = "未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证）"

    if prov:
        repo_str = str(prov.get("upstream_repo", "—")).replace("https://github.com/", "")
        sha_raw = str(prov.get("commit_sha", "—"))
        sha_str = f"`{sha_raw[:10]}`（完整 SHA `{sha_raw}`）" if len(sha_raw) >= 12 else f"`{sha_raw}`"
        src_file_str = f"`{prov.get('source_file', '—')}`"
        symbol_str = f"`{prov.get('symbol', '—')}`"
        lic_str = str(prov.get("license", "—"))
        err_val = prov.get("verified_1to1_max_abs_err_fp64")
        err_str = f"**已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = {float(err_val):.3e}`）" if err_val is not None else "已登记 `provenance.yaml`"
    elif up_model:
        repo_str = up_model["repo"]
        sha_raw = str(up_model.get("commit_sha", "—"))
        sha_str = f"`{sha_raw[:10]}`（完整 SHA `{sha_raw}`）"
        src_file_str = ", ".join(f"`{f}`" for f in up_model.get("source_files", []))
        lic_str = str(up_model.get("license", "—"))

    # Live audit metrics line
    if audit_rec:
        stars_s = _fmt_int(audit_rec.get("stars"))
        iss_s = _fmt_int(audit_rec.get("issues_total"))
        push_s = audit_rec.get("last_push") or "—"
        p30_s = _fmt_int(audit_rec.get("pypi_30d"))
        cites_s = _fmt_int(audit_rec.get("citations"))
        cpy_v = audit_rec.get("cites_per_year")
        cpy_s = f"{cpy_v:.0f}/年" if cpy_v is not None else "—"
        tier_s = audit_rec.get("tier") or "—"
        metrics_md = (
            f"| 开源仓库与活跃度 | `{audit_rec['repo']}` · Stars: **{stars_s}★** · 累计 Issue/PR: **{iss_s}** · 最近提交: `{push_s}` |\n"
            f"| 真实装机与学术引用 | PyPI 近 30 天下载: **{p30_s}** · OpenAlex 实测引用: **{cites_s}**（年均 {cpy_s}）· 验活分级: **`{tier_s}`** |"
        )
    elif up_model:
        metrics_md = (
            f"| 开源仓库与星标 | `{up_model['repo']}` · Stars: **{_fmt_int(up_model.get('stars'))}★** · 协议: `{lic_str}` |"
        )
    else:
        metrics_md = (
            f"| 上游库与生态引用 | `{ref_libs}`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |"
        )

    # Proto inputs/outputs/attrs summary + precision thresholds
    in_lines = []
    for item in proto.get("inputs", []):
        dt = item.get("dtypes", item.get("dtype", "—"))
        in_lines.append(f"`{item['name']}` ({dt}, shape: `{item.get('shape', '—')}`)")
    out_lines = []
    no_compare_outs = []
    for item in proto.get("outputs", []):
        dt = item.get("dtypes", item.get("dtype", "—"))
        cmp_flag = item.get("compare", True)
        tag = "" if cmp_flag else " **[`compare: false` 非确定性索引不逐元素强比]**"
        if not cmp_flag:
            no_compare_outs.append(item["name"])
        out_lines.append(f"`{item['name']}` ({dt}, shape: `{item.get('shape', '—')}`){tag}")
    attr_lines = [
        f"`{a['name']}` (default=`{a.get('default', '—')}`)"
        for a in (proto.get("attrs") or [])
    ]

    custom_thr = proto.get("precision_thresholds") or {}
    if custom_thr:
        thr_note = "本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：" + ", ".join(
            f"`{k}: {v}`" for k, v in custom_thr.items()
        )
    else:
        thr_note = "本算子采用华为 `CANN Bench` Table 4 标准默认阈值（`float32: 2^-13 ≈ 1.22e-4`，`float16: 2^-10 ≈ 9.77e-4`，`bfloat16: 2^-7 ≈ 7.81e-3`）。"

    cmp_note = (
        f"注：输出 `{', '.join(no_compare_outs)}` 在 `proto.yaml` 中标记为 `compare: false`（例如并列距离下的非唯一索引序），评测器自动跳过其逐元素比对。"
        if no_compare_outs
        else "全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。"
    )

    block = f"""{START_MARKER}

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `{op_id}` · `{op_name}`（CANN 原型名：`{proto.get('name', op_name)}`） |
| **主线归属（Track / 范式 / 级别）** | **`{track}`** · `{math_cat}` · **`{level}`** · 优先级 `{priority}` · 昇腾分批 `{ascend_batch}` |
| **计算特征与求导需求** | 瓶颈模式：`{compute_pattern}` · 求导要求：`{grad_req}` · 主测精度：`{dtypes}` |
| **适用科学域 & 业务需求映射** | 科学域：`{sci_domains}` · 潜在服务套件：`{ms_suites}` |
| **从哪来（代表论文 / 项目）** | {landmark} |
| **源模型与关联库 / Issues** | 源模型：`{source_models}` · 关联库/Issue：`{ref_libs}` |
| **遴选理由** | {rationale} |
| **上游源码血统（Pinned SHA）** | 仓库：`{repo_str}` · Commit：{sha_str} · 源文件：{src_file_str} · 符号：{symbol_str} · 协议：`{lic_str}` |
| **上游 1:1 对齐状态** | {err_str} |
{metrics_md}

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **{n_pub + n_hid} 条测例**（**{n_pub} Public** 正交压力矩阵同步于 `cases.csv` + **{n_hid} Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：{'; '.join(in_lines) if in_lines else '—'}
  * **输出（Outputs）**：{'; '.join(out_lines) if out_lines else '—'}
  * **属性（Attrs）**：{'; '.join(attr_lines) if attr_lines else '无'}
* **防作弊红线**：{anti_cheat}
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：{thr_note} {cmp_note}

{END_MARKER}
"""
    return block


def main() -> None:
    parser = argparse.ArgumentParser(description="Update all 82 ASK task desc.md files with standardized spec blocks")
    parser.add_argument("--audit-json", type=str, default="", help="Optional path to audit_upstream_usage.py JSON output")
    args = parser.parse_args()

    ops_rows = {
        r["op_name"]: r
        for r in csv.DictReader((ROOT / "catalog" / "operators_v2.csv").open(encoding="utf-8"))
    }
    audit_path = Path(args.audit_json) if args.audit_json else None
    up_by_op, up_by_repo, audit_by_repo = load_upstream_maps(audit_path)

    task_dirs = sorted(p.parent for p in (ROOT / "tasks").rglob("proto.yaml"))
    updated = 0
    for tdir in task_dirs:
        op_name = tdir.name
        cat_row = ops_rows[op_name]
        proto = yaml.safe_load((tdir / "proto.yaml").read_text(encoding="utf-8"))["operator"]
        cases_cfg = yaml.safe_load((tdir / "cases.yaml").read_text(encoding="utf-8"))
        prov_path = tdir / "provenance.yaml"
        prov = yaml.safe_load(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else None

        up_model = up_by_op.get(op_name)
        audit_rec = None
        if prov and prov.get("upstream_repo"):
            rkey = str(prov["upstream_repo"]).replace("https://github.com/", "").lower()
            audit_rec = audit_by_repo.get(rkey)
            if up_model is None:
                up_model = up_by_repo.get(rkey)
        if audit_rec is None and up_model:
            audit_rec = audit_by_repo.get(up_model["repo"].lower())

        block = build_standard_block(tdir, cat_row, proto, cases_cfg, prov, up_model, audit_rec)
        desc_path = tdir / "desc.md"
        orig = desc_path.read_text(encoding="utf-8")
        if START_MARKER in orig and END_MARKER in orig:
            pre = orig.split(START_MARKER)[0].rstrip()
            post = orig.split(END_MARKER)[1].lstrip()
            new_text = pre + "\n\n" + block.strip() + ("\n\n" + post if post else "\n")
        else:
            new_text = orig.rstrip() + "\n\n" + block.strip() + "\n"
        desc_path.write_text(new_text, encoding="utf-8")
        updated += 1

    print(f"Updated standardized ASK specification block in {updated}/{len(task_dirs)} tasks.")


if __name__ == "__main__":
    main()
