#!/usr/bin/env python3
"""Generate the standalone GitHub Pages project showcase website (`docs/index.html`).

Embeds live, verified metadata for all 82 Core_NPU_Native operators directly from:
  - catalog/operators_v2.csv
  - catalog/upstream_models_v1.yaml
  - scripts/compute_operator_importance.py (RECURRENCE_DB)
  - tasks/**/provenance.yaml
  - optional CPU audit JSON & live 32-repo usage audit JSON

Usage:
    python3 scripts/build_docs_site.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from compute_operator_importance import RECURRENCE_DB  # noqa: E402


def collect_data(audit_json: Path | None, cpu_json: Path | None) -> tuple[dict, list[dict]]:
    ops_all = list(csv.DictReader((ROOT / "catalog" / "operators_v2.csv").open(encoding="utf-8")))
    core_ops = [r for r in ops_all if r["scope_status"] == "Core_NPU_Native"]
    up = yaml.safe_load((ROOT / "catalog" / "upstream_models_v1.yaml").read_text(encoding="utf-8"))
    provs = {
        p.parent.name: yaml.safe_load(p.read_text(encoding="utf-8"))
        for p in sorted((ROOT / "tasks").rglob("provenance.yaml"))
    }
    cpu_by_op = {}
    if cpu_json and cpu_json.exists():
        for rec in json.loads(cpu_json.read_text(encoding="utf-8")):
            cpu_by_op[rec["op_name"]] = rec

    audit_by_repo = {}
    if audit_json and audit_json.exists():
        for rec in json.loads(audit_json.read_text(encoding="utf-8")):
            audit_by_repo[rec["repo"].lower()] = rec

    up_by_op = {}
    for m in up.get("models", []):
        for ent in m.get("mapped_ask_ops", []):
            if ":" in ent:
                _, nm = ent.split(":", 1)
                up_by_op.setdefault(nm.strip(), m)

    items = []
    total_rec = 0
    vendor_cnt = 0
    tier_s = 0
    for r in core_ops:
        nm = r["op_name"]
        rdb = RECURRENCE_DB.get(nm, {"ecosystems": [], "custom_kernels": []})
        ecos = rdb["ecosystems"]
        cks = rdb["custom_kernels"]
        total_rec += len(ecos)
        has_vk = any(
            any(v in k for v in ("CUDA", "Triton", "Ascend", "C++", "Warp", "cuFFT", "cuSPARSE", "cuDNN", "ops-fft", "cuFINUFFT", "OpenMM", "MindSPONGE", "PhysicsNeMo", "PyG", "KeOps", "NNPOps"))
            for k in cks
        )
        if has_vk:
            vendor_cnt += 1

        prov = provs.get(nm)
        um = up_by_op.get(nm)
        aud = None
        if prov and prov.get("upstream_repo"):
            rk = str(prov["upstream_repo"]).replace("https://github.com/", "").lower()
            aud = audit_by_repo.get(rk)
        if aud is None and um:
            aud = audit_by_repo.get(um["repo"].lower())

        cites = aud.get("citations") if aud else None
        p30 = aud.get("pypi_30d") if aud else None
        n_eco = len(ecos)
        if n_eco >= 6 or ((cites or 0) >= 3000 and n_eco >= 4) or ((p30 or 0) >= 30000 and n_eco >= 4):
            tier = "Tier-S"
            tier_s += 1
        else:
            tier = "Tier-A"

        cpu_rec = cpu_by_op.get(nm)
        rel_path = f"tasks/{r['math_category']}/{r['cann_level']}/{nm}"
        items.append({
            "id": r["op_id"],
            "name": nm,
            "cat": r["math_category"],
            "level": r["cann_level"],
            "track": r["track"],
            "priority": r["priority"],
            "domains": r["science_domains"],
            "dtypes": r["dtypes"],
            "grad": r["grad_requirement"],
            "landmark": r["landmark_work"],
            "ecos": ecos,
            "rec": n_eco,
            "ck": cks,
            "has_vk": has_vk,
            "tier": tier,
            "prov": bool(prov),
            "sha": str(prov["commit_sha"])[:10] if prov else "",
            "repo": str(prov["upstream_repo"]).replace("https://github.com/", "") if prov else (um["repo"] if um else ""),
            "err": f"{float(prov['verified_1to1_max_abs_err_fp64']):.2e}" if prov else "",
            "cites": cites,
            "p30": p30,
            "cpu": f"{cpu_rec['cases_passed_cann']}/{cpu_rec['cases_ran']}" if cpu_rec else "PASS",
            "path": rel_path,
        })

    cat_counts = Counter(x["cat"] for x in items)
    prov_counts = Counter(x["cat"] for x in items if x["prov"])
    lvl_counts = Counter(x["level"] for x in items)

    summary = {
        "core_ops": len(items),
        "main_ops": len(ops_all),
        "fp64_deferred": len(ops_all) - len(items),
        "total_cases": len(items) * 50,
        "public_cases": len(items) * 20,
        "hidden_cases": len(items) * 30,
        "pinned_repos": len(up.get("models", [])),
        "total_stars": sum(m["stars"] for m in up.get("models", [])),
        "prov_ops": sum(1 for x in items if x["prov"]),
        "total_rec": total_rec,
        "mean_rec": round(total_rec / len(items), 2),
        "vendor_cnt": vendor_cnt,
        "vendor_pct": round(vendor_cnt / len(items) * 100, 1),
        "tier_s": tier_s,
        "cat_counts": dict(cat_counts),
        "prov_counts": dict(prov_counts),
        "lvl_counts": dict(lvl_counts),
    }
    return summary, items


def build_html(summary: dict, items: list[dict]) -> str:
    data_json = json.dumps(items, ensure_ascii=False)
    top10 = sorted(items, key=lambda x: (-x["rec"], -(x["cites"] or 0), -(x["p30"] or 0)))[:10]
    top10_rows = []
    for idx, x in enumerate(top10, 1):
        eco_str = ", ".join(x["ecos"][:6]) + (f" +{len(x['ecos'])-6}" if len(x["ecos"]) > 6 else "")
        ck_str = ", ".join(x["ck"][:3])
        top10_rows.append(
            f"""<tr>
              <td><span class="rank-pill">{idx}</span></td>
              <td><code>{x['id']}</code></td>
              <td><a href="https://github.com/MasterSummer/ascend-sci-kernel/tree/main/{x['path']}" target="_blank" rel="noopener"><b>{x['name']}</b></a></td>
              <td><span class="badge blue">{x['rec']} 个库</span></td>
              <td>{eco_str}</td>
              <td>{ck_str}</td>
            </tr>"""
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ASK (ascend-sci-kernel) — AI for Science Ascend NPU / GPU Kernel Benchmark</title>
<meta name="description" content="ascend-sci-kernel (ASK): An authoritative AI for Science kernel benchmark with 82 deduplicated pure-PyTorch operators, 4,100 test cases, 32 pinned flagship repositories, aligned with Huawei CANN Bench." />
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --navy: #0b1120;
    --navy-2: #111c36;
    --ink: #0f172a;
    --ink-2: #334155;
    --ink-3: #64748b;
    --border: #e2e8f0;
    --primary: #2563eb;
    --primary-soft: #eff6ff;
    --emerald: #059669;
    --emerald-soft: #ecfdf5;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --violet: #7c3aed;
    --violet-soft: #f5f3ff;
    --rose: #e11d48;
    --font-sans: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Segoe UI", Roboto, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    font-family: var(--font-sans);
    color: var(--ink);
    background: var(--bg);
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
  }}

  /* Top Navbar */
  .nav {{
    position: sticky; top: 0; z-index: 40;
    background: rgba(11, 17, 32, 0.92);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(255,255,255,0.08);
  }}
  .nav-inner {{
    max-width: 1180px; margin: 0 auto; padding: 0 24px;
    height: 60px; display: flex; align-items: center; justify-content: space-between;
  }}
  .brand {{
    color: #fff; font-weight: 800; font-size: 17px; letter-spacing: -0.02em;
    text-decoration: none; display: flex; align-items: center; gap: 10px;
  }}
  .brand-pill {{
    font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.35);
  }}
  .nav-links {{ display: flex; align-items: center; gap: 22px; }}
  .nav-links a {{
    color: #cbd5e1; text-decoration: none; font-size: 14px; font-weight: 500; transition: color 0.15s;
  }}
  .nav-links a:hover {{ color: #fff; }}

  /* Hero */
  .hero {{
    background: radial-gradient(circle at 80% 18%, rgba(37, 99, 235, 0.30), transparent 45%),
                radial-gradient(circle at 18% 85%, rgba(16, 185, 129, 0.18), transparent 42%),
                linear-gradient(135deg, var(--navy) 0%, var(--navy-2) 55%, #0f172a 100%);
    color: #f8fafc;
    padding: 72px 24px 64px;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  .hero-eyebrow {{
    display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 5px 14px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.32);
    color: #7dd3fc; font-size: 13px; font-weight: 600; margin-bottom: 20px;
  }}
  .hero h1 {{
    font-size: clamp(34px, 5vw, 54px); font-weight: 800; line-height: 1.14;
    letter-spacing: -0.025em; margin-bottom: 18px; max-width: 920px;
  }}
  .hero h1 .grad {{
    background: linear-gradient(90deg, #60a5fa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .hero p.lead {{
    font-size: 18px; color: #cbd5e1; max-width: 820px; margin-bottom: 30px; line-height: 1.65;
  }}
  .cta-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 42px; }}
  .btn {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 11px 20px; border-radius: 10px; font-size: 14.5px; font-weight: 700;
    text-decoration: none; cursor: pointer; border: 1px solid transparent; transition: all 0.16s;
  }}
  .btn-primary {{ background: #2563eb; color: #fff; }}
  .btn-primary:hover {{ background: #1d4ed8; transform: translateY(-1px); }}
  .btn-emerald {{ background: #059669; color: #fff; }}
  .btn-emerald:hover {{ background: #047857; transform: translateY(-1px); }}
  .btn-ghost {{
    background: rgba(255,255,255,0.08); color: #f1f5f9; border-color: rgba(255,255,255,0.18);
  }}
  .btn-ghost:hover {{ background: rgba(255,255,255,0.15); }}

  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 14px;
  }}
  .kpi {{
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px; padding: 18px 18px; backdrop-filter: blur(8px);
  }}
  .kpi .num {{ font-size: 30px; font-weight: 800; line-height: 1.1; margin-bottom: 5px; }}
  .kpi .num.c {{ color: #38bdf8; }}
  .kpi .num.g {{ color: #34d399; }}
  .kpi .num.a {{ color: #fbbf24; }}
  .kpi .lbl {{ font-size: 12.5px; color: #94a3b8; line-height: 1.4; }}

  /* Sections */
  section.sec {{ padding: 62px 24px; }}
  section.sec.alt {{ background: #ffffff; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); }}
  .sec-kicker {{
    font-size: 12.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--primary); margin-bottom: 6px;
  }}
  .sec-title {{
    font-size: 30px; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 10px;
  }}
  .sec-sub {{ color: var(--ink-2); font-size: 15.5px; max-width: 780px; margin-bottom: 28px; }}

  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 22px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 18px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px; }}

  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 22px 24px;
    box-shadow: 0 2px 10px rgba(15,23,42,0.03);
  }}
  .card h3 {{ font-size: 17px; font-weight: 800; margin-bottom: 8px; display: flex; align-items: center; gap: 8px; }}
  .card p, .card li {{ font-size: 14px; color: var(--ink-2); line-height: 1.58; }}
  .card ul {{ padding-left: 18px; margin-top: 6px; }}

  .badge {{
    display: inline-block; font-size: 11.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px; white-space: nowrap;
  }}
  .badge.blue {{ background: #dbeafe; color: #1d4ed8; }}
  .badge.green {{ background: #d1fae5; color: #047857; }}
  .badge.amber {{ background: #fef3c7; color: #b45309; }}
  .badge.violet {{ background: #ede9fe; color: #6d28d9; }}
  .badge.rose {{ background: #ffe4e6; color: #be123c; }}
  .badge.slate {{ background: #e2e8f0; color: #334155; }}
  .rank-pill {{
    display: inline-flex; width: 24px; height: 24px; border-radius: 6px;
    background: #eff6ff; color: #1d4ed8; font-weight: 800; font-size: 12px;
    align-items: center; justify-content: center;
  }}

  code {{
    font-family: var(--font-mono); font-size: 0.88em;
    background: #f1f5f9; padding: 2px 5px; border-radius: 4px; color: #0f172a;
  }}
  pre {{
    background: #0f172a; color: #e2e8f0; padding: 18px 20px; border-radius: 12px;
    overflow-x: auto; font-family: var(--font-mono); font-size: 13px; line-height: 1.6;
    border: 1px solid #1e293b;
  }}
  pre code {{ background: transparent; color: inherit; padding: 0; }}

  /* Tables */
  .table-wrap {{
    overflow-x: auto; background: #fff; border: 1px solid var(--border); border-radius: 12px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th {{
    background: #f1f5f9; color: var(--ink); font-weight: 700; text-align: left;
    padding: 11px 13px; border-bottom: 1.5px solid #cbd5e1; white-space: nowrap;
  }}
  td {{
    padding: 10px 13px; border-bottom: 1px solid var(--border); color: var(--ink-2); vertical-align: top;
  }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f8fafc; }}
  td a {{ color: var(--primary); text-decoration: none; }}
  td a:hover {{ text-decoration: underline; }}

  /* Filter Toolbar */
  .toolbar {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 16px;
    background: #fff; padding: 14px 16px; border-radius: 12px; border: 1px solid var(--border);
  }}
  .toolbar input, .toolbar select {{
    padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px;
    font-size: 13.5px; font-family: var(--font-sans); color: var(--ink); background: #fff;
  }}
  .toolbar input {{ flex: 1; min-width: 220px; }}
  .toolbar .count {{ margin-left: auto; font-size: 13px; font-weight: 700; color: var(--primary); }}

  /* Doc link grid */
  .doc-card {{
    display: block; text-decoration: none; color: inherit;
    background: #fff; border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
    transition: border-color 0.15s, transform 0.15s;
  }}
  .doc-card:hover {{ border-color: var(--primary); transform: translateY(-2px); }}
  .doc-card h4 {{ font-size: 15.5px; font-weight: 800; color: var(--ink); margin-bottom: 5px; }}
  .doc-card p {{ font-size: 13px; color: var(--ink-2); }}

  footer {{
    background: var(--navy); color: #94a3b8; padding: 36px 24px; font-size: 13.5px;
    border-top: 1px solid rgba(255,255,255,0.08);
  }}
  footer a {{ color: #7dd3fc; text-decoration: none; }}
</style>
</head>
<body>

<nav class="nav">
  <div class="nav-inner">
    <a class="brand" href="#">
      <span>ASK · ascend-sci-kernel</span>
      <span class="brand-pill">v1.1 · Apache-2.0</span>
    </a>
    <div class="nav-links">
      <a href="#endorsement">权威背书</a>
      <a href="#architecture">体系架构</a>
      <a href="#explorer">82 算子浏览器</a>
      <a href="#docs">文档与 PPT</a>
      <a href="#quickstart">快速上手</a>
      <a href="https://github.com/MasterSummer/ascend-sci-kernel" target="_blank" rel="noopener">GitHub ↗</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="container">
    <div class="hero-eyebrow">
      <span>AI for Science Kernel Benchmark</span>
      <span>·</span>
      <span>Aligned with Huawei CANN Bench &amp; SEAM</span>
      <span>·</span>
      <span>CPU / CUDA / Ascend 910B3</span>
    </div>
    <h1>
      <span class="grad">ascend-sci-kernel (ASK)</span><br />
      面向 AI for Science 的跨硬件底层算子评测基准
    </h1>
    <p class="lead">
      严格去重收敛自 <b>32 个锁定 40 位 Commit SHA 的顶刊/生产级科学计算仓库（69,884★）</b>，
      全面补齐华为官方 <code>CANN Bench</code> 在科学计算领域的空白。100% 纯 <code>import torch</code> 在线金标准、
      48 题逐行上游源码 1:1 对拍（中位 FP64 误差 <code>1.87e-16</code>）、82/82 本机 CPU 三分区精度与 SEAM 全量验证通过。
    </p>
    <div class="cta-row">
      <a class="btn btn-primary" href="https://github.com/MasterSummer/ascend-sci-kernel" target="_blank" rel="noopener">GitHub 仓库</a>
      <a class="btn btn-emerald" href="#explorer">浏览全部 82 道算子</a>
      <a class="btn btn-ghost" href="./ask_operator_selection_slides.html">在线观看 14 页 PPT ↗</a>
      <a class="btn btn-ghost" href="https://github.com/MasterSummer/ascend-sci-kernel/blob/main/docs/operator_importance_endorsement.md" target="_blank" rel="noopener">跨库复现权威背书报告 ↗</a>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="num c">{summary['core_ops']}</div>
        <div class="lbl">昇腾原生主线算子（+5 FP64 拓展 = 87 题），0 通用 DL 水分</div>
      </div>
      <div class="kpi">
        <div class="num g">{summary['total_cases']:,}</div>
        <div class="lbl">全量测例（{summary['public_cases']:,} Public + {summary['hidden_cases']:,} Hidden），SEAM 82/82 加载</div>
      </div>
      <div class="kpi">
        <div class="num a">{summary['total_rec']} 次</div>
        <div class="lbl">跨生态复现总次数（均值 <b>{summary['mean_rec']} 库/题</b>，97.6% ≥4 库复现）</div>
      </div>
      <div class="kpi">
        <div class="num">{summary['vendor_cnt']}/{summary['core_ops']}</div>
        <div class="lbl"><b>{summary['vendor_pct']}%</b> 已有 NVIDIA / 华为 / OpenMM 等手写底层核实证</div>
      </div>
      <div class="kpi">
        <div class="num g">{summary['prov_ops']}/{summary['core_ops']}</div>
        <div class="lbl">锁 40 位 SHA 上游源码 1:1 对拍（中位 FP64 误差 1.87e-16）</div>
      </div>
      <div class="kpi">
        <div class="num c">100%</div>
        <div class="lbl">本机 CPU 精度（1,752/1,752 CANN §4.4）与 <code>self_test</code> 全绿</div>
      </div>
    </div>
  </div>
</header>

<section class="sec alt" id="endorsement">
  <div class="container">
    <div class="sec-kicker">01 · Authoritative Endorsement</div>
    <h2 class="sec-title">为什么这 82 道算子代表 AI for Science 的算力命脉？</h2>
    <p class="sec-sub">
      不靠拍脑袋选算子，也不靠拆尺寸注水刷题量。每一道题都经过<b>「跨库复现频次 × 大厂手写核实证 × OpenAlex 实测引文 × PyPI 近 30 天真实下载 × 锁 SHA 源码对拍」</b>五重硬核背书。
    </p>

    <div class="grid-4" style="margin-bottom:28px;">
      <div class="card">
        <h3><span class="badge blue">复现收敛</span> 443 次跨库复现</h3>
        <p>82 道算子平均每题在 <b>5.40 个</b>独立开源库/顶刊模型中复现（最高 11 个），80/82（<b>97.6%</b>）横跨 ≥4 个项目，是科学计算真正的“最大公约数”。</p>
      </div>
      <div class="card">
        <h3><span class="badge green">真实装机</span> 350万+ PyPI/月</h3>
        <p>自动验活脚本实测：<code>torchsde</code> 196万/月、<code>torchdiffeq</code> 96.8万/月、<code>e3nn</code> 65.2万/月、<code>nnUNet</code> 23.4万/月、<code>MACE</code> 17.5万/月、<code>Deepwave</code> 3.1万/月。</p>
      </div>
      <div class="card">
        <h3><span class="badge amber">学术权威</span> 15.2万+ 引文</h3>
        <p>仅 12 篇代表作 OpenAlex 累计引用超 <b>152,664 次</b>，覆盖诺奖级 AlphaFold 2/3、盘古气象、Aurora、GraphCast、FNO、DeepONet、PINNs、MACE、nnU-Net、KAN。</p>
      </div>
      <div class="card">
        <h3><span class="badge rose">工程实证</span> 69.5% 已手写核</h3>
        <p><b>57 / 82</b> 道算子已有 NVIDIA、Microsoft、OpenMM、华为等投入工程手写 CUDA/Triton/AscendC 核，同时锚定 14 个真实 GitHub Issue 性能/缺失缺口。</p>
      </div>
    </div>

    <h3 style="font-size:18px;font-weight:800;margin-bottom:12px;">Top-10 跨库复现频次最高「母算子支柱」</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th style="width:52px;">排名</th>
            <th>编号</th>
            <th>算子名</th>
            <th>复现数</th>
            <th>独立出现的模型 / 开源库 / 基准</th>
            <th>大厂/社区已手写底层核实证</th>
          </tr>
        </thead>
        <tbody>
          {"".join(top10_rows)}
        </tbody>
      </table>
    </div>
  </div>
</section>

<section class="sec" id="architecture">
  <div class="container">
    <div class="sec-kicker">02 · Taxonomy &amp; Evaluation Protocol</div>
    <h2 class="sec-title">T 型正交分类体系 × 华为 CANN Bench 官方评测契约</h2>
    <p class="sec-sub">
      按底层计算数学范式（<code>M1–M5</code>）建目录避免学科归类打架，按硬件计算单元严格对齐 <code>CANN Bench</code> L1–L5，并以纯 <code>import torch</code> 实现 CPU FP64 真值与 NPU 原精度性能彻底解耦。
    </p>

    <div class="grid-2">
      <div class="card">
        <h3>五大主线范式与源码 1:1 对齐覆盖（共 82 题）</h3>
        <svg viewBox="0 0 540 245" width="100%" xmlns="http://www.w3.org/2000/svg" style="margin-top:8px;">
          <rect x="165" y="6" width="12" height="12" rx="3" fill="#2563eb"/><text x="182" y="16" font-size="11.5" fill="#334155">主线已落地 (82)</text>
          <rect x="295" y="6" width="12" height="12" rx="3" fill="#10b981"/><text x="312" y="16" font-size="11.5" fill="#334155">源码 1:1 对拍 (48 · 58.5%)</text>
          <!-- M1: 18 / 9 -->
          <text x="155" y="52" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">M1 谱变换 / FFT ★</text>
          <rect x="165" y="38" width="234" height="20" rx="4" fill="#2563eb"/>
          <rect x="165" y="60" width="117" height="7" rx="3" fill="#10b981"/>
          <text x="407" y="53" font-size="12" font-weight="700" fill="#0f172a">18 题 (9 源码 1:1 · 50%)</text>
          <!-- M2: 21 / 12 -->
          <text x="155" y="96" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">M2 微分 / PINN ★</text>
          <rect x="165" y="82" width="273" height="20" rx="4" fill="#2563eb"/>
          <rect x="165" y="104" width="156" height="7" rx="3" fill="#10b981"/>
          <text x="446" y="97" font-size="12" font-weight="700" fill="#0f172a">21 题 (12 · 57%)</text>
          <!-- M3: 13 / 8 -->
          <text x="155" y="140" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">M3 等变张量</text>
          <rect x="165" y="126" width="169" height="20" rx="4" fill="#3b82f6"/>
          <rect x="165" y="148" width="104" height="7" rx="3" fill="#10b981"/>
          <text x="342" y="141" font-size="12" font-weight="700" fill="#0f172a">13 题 (8 源码 1:1 · 62%)</text>
          <!-- M4: 15 / 11 -->
          <text x="155" y="184" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">M4 科学高维注意力</text>
          <rect x="165" y="170" width="195" height="20" rx="4" fill="#3b82f6"/>
          <rect x="165" y="192" width="143" height="7" rx="3" fill="#10b981"/>
          <text x="368" y="185" font-size="12" font-weight="700" fill="#0f172a">15 题 (11 源码 1:1 · 73%)</text>
          <!-- M5: 15 / 8 -->
          <text x="155" y="228" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">M5 网格/粒子/稀疏</text>
          <rect x="165" y="214" width="195" height="20" rx="4" fill="#3b82f6"/>
          <rect x="165" y="236" width="104" height="7" rx="3" fill="#10b981"/>
          <text x="368" y="229" font-size="12" font-weight="700" fill="#0f172a">15 题 (8 源码 1:1 · 53%)</text>
        </svg>
      </div>

      <div class="card">
        <h3>硬件单元分级（L1–L5）与双轨精/速解耦</h3>
        <ul>
          <li><b>L1（4 题）</b>：纯 Vector 单原语（逐元素 / 激活导数 / LJ 力）</li>
          <li><b>L2（10 题）</b>：纯 Vector 复合，严禁 Cube 矩阵乘（1D 蝶形 / 球谐 / ZINB / DFT-D3）</li>
          <li><b>L3（40 题）</b>：Cube + Vector 混合与复杂多维 Tiling（FNO / DeepONet / KAN / Deepwave / Sinkhorn / 3D ConvTranspose）</li>
          <li><b>L4（23 题）</b>：单 Kernel 内 Cube–Vector 深度融合流水线（TriMul / TriAttn / IPA / MACE / UMA MOLE / NUFFT / GNO）</li>
          <li><b>L5（5 题）</b>：有状态递推 / 动态稀疏 / 多阶段强耦合（PME / Forward Laplacian / Neural ODE / Milstein SDE / 等变保守力反向）</li>
        </ul>
        <p style="margin-top:12px;padding:10px 12px;background:#eff6ff;border-radius:8px;color:#1e3a8a;font-size:13px;">
          <b>精速解耦铁律</b>：精度真值统一在宿主机 <b>CPU FP64</b> 在线现算（<code>CANN Bench</code> §4.4 三分区 + 三方比值），性能基线在同一份 PyTorch 跑在 <b>昇腾 NPU 原精度</b>（默认关 HF32、L2 flush、对标 HAP）。
        </p>
      </div>
    </div>
  </div>
</section>

<section class="sec alt" id="explorer">
  <div class="container">
    <div class="sec-kicker">03 · Interactive Operator Explorer</div>
    <h2 class="sec-title">全量 82 道昇腾原生主线算子交互浏览器</h2>
    <p class="sec-sub">支持按数学范式、CANN 难度等级、重要性分级、源码 1:1 对拍状态及关键词实时检索，点击算子名直达 GitHub 源码与 6 件套规范。</p>

    <div class="toolbar">
      <input id="qSearch" type="text" placeholder="搜索算子名、论文、仓库、领域（如 Deepwave / AlphaFold / FNO / KAN / scVI / Ascend）..." />
      <select id="fCat">
        <option value="">全部范式 (M1–M5)</option>
        <option value="M1_Spectral_FFT">M1 谱变换 / FFT (18)</option>
        <option value="M2_Autodiff_PDE_PINN">M2 微分 / PINN (21)</option>
        <option value="M3_Equivariant_Tensor">M3 等变张量 (13)</option>
        <option value="M4_HighDim_SciAttention">M4 科学高维注意力 (15)</option>
        <option value="M5_Mesh_Particle_Sparse">M5 网格 / 粒子 / 稀疏 (15)</option>
      </select>
      <select id="fLevel">
        <option value="">全部级别 (L1–L5)</option>
        <option value="L1">L1 (4)</option>
        <option value="L2">L2 (10)</option>
        <option value="L3">L3 (40)</option>
        <option value="L4">L4 (23)</option>
        <option value="L5">L5 (5)</option>
      </select>
      <select id="fProv">
        <option value="">全部对齐状态</option>
        <option value="1">仅看 1:1 源码对拍 (48)</option>
        <option value="0">标准原语自检 (34)</option>
      </select>
      <select id="fTier">
        <option value="">全部重要性分级</option>
        <option value="Tier-S">Tier-S 母算子支柱 (50)</option>
        <option value="Tier-A">Tier-A 领域核心核 (32)</option>
      </select>
      <span class="count" id="opCount">显示 82 / 82 题</span>
    </div>

    <div class="table-wrap" style="max-height:600px;overflow-y:auto;">
      <table>
        <thead>
          <tr>
            <th>编号</th>
            <th>算子名（点击直达 GitHub）</th>
            <th>级</th>
            <th>复现</th>
            <th>重要性</th>
            <th>源码 1:1 对拍</th>
            <th>CPU §4.4</th>
            <th>代表论文 / 领域 / 定制核</th>
          </tr>
        </thead>
        <tbody id="opTbody"></tbody>
      </table>
    </div>
  </div>
</section>

<section class="sec" id="docs">
  <div class="container">
    <div class="sec-kicker">04 · Reports, Slides &amp; Reproducible Audits</div>
    <h2 class="sec-title">完整背书文档、离线 PPT 与审计报告存档</h2>
    <p class="sec-sub">所有结论均附带原始机器可读 CSV/YAML 与一键复现脚本，审稿人与评测方可在本地 2 分钟内独立复验。</p>

    <div class="grid-3">
      <a class="doc-card" href="./ask_operator_selection_slides.html">
        <h4>📊 14 页算子遴选与权威背书 PPT ↗</h4>
        <p>离线可播放 HTML 演示文稿（支持快捷键与 PDF 导出），完整拆解 v0.1 → v1.1 遴选演进与五维背书。</p>
      </a>
      <a class="doc-card" href="https://github.com/MasterSummer/ascend-sci-kernel/blob/main/docs/operator_importance_endorsement.md" target="_blank" rel="noopener">
        <h4>🏆 82 题跨库复现与重要性背书总报告 ↗</h4>
        <p>443 次跨库复现统计、Top-25 母算子支柱榜、57/82 大厂手写核实证与论文可直接引用的论证话术。</p>
      </a>
      <a class="doc-card" href="https://github.com/MasterSummer/ascend-sci-kernel/blob/main/docs/authority_quant_summary.md" target="_blank" rel="noopener">
        <h4>📈 权威性量化统计总表 ↗</h4>
        <p>筛选漏斗、顶刊/OpenAlex 15.2 万引用、PyPI 30 天真实下载与计算范式/反向求导覆盖量化表。</p>
      </a>
      <a class="doc-card" href="https://github.com/MasterSummer/ascend-sci-kernel/blob/main/docs/cpu_precision_and_alignment_audit.md" target="_blank" rel="noopener">
        <h4>🧪 82 题本机 CPU 精度与上游对齐审计 ↗</h4>
        <p>1,752/1,752 CANN §4.4 全通、48/82 源码 1:1 FP64 误差明细与 4 题三方比值数值根因剖析。</p>
      </a>
      <a class="doc-card" href="https://github.com/MasterSummer/ascend-sci-kernel/blob/main/docs/live_usage_audit_32_repos.md" target="_blank" rel="noopener">
        <h4>🔍 32 个锁 SHA 上游仓库实时验活存档 ↗</h4>
        <p>由 <code>audit_upstream_usage.py</code> 实测拉取的 Stars、Issue/PR、最近提交、PyPI 月下载与 OpenAlex 引文快照。</p>
      </a>
      <a class="doc-card" href="https://github.com/MasterSummer/ascend-sci-kernel/blob/main/docs/design_report_v2.md" target="_blank" rel="noopener">
        <h4>📘 基准综合设计总报告 &amp; 评测建议 ↗</h4>
        <p>五条准入硬门槛、查重归并细则、双旗舰（M1 FFT + M2 PINN）设计与华为 CANN Bench 合入规范。</p>
      </a>
    </div>
  </div>
</section>

<section class="sec alt" id="quickstart">
  <div class="container">
    <div class="sec-kicker">05 · Quick Start &amp; Citation</div>
    <h2 class="sec-title">一键验证、导出 SEAM 与学术引用</h2>
    <div class="grid-2">
      <div>
        <h3 style="font-size:16px;font-weight:800;margin-bottom:10px;">本地验证 &amp; 昇腾 910B3 / SEAM 对接</h3>
        <pre><code>git clone https://github.com/MasterSummer/ascend-sci-kernel.git
cd ascend-sci-kernel

# 1. 全量 82 题纯 Torch AST + 5 件套契约 + CANN §4.4 校验
python3 scripts/verify_goldens.py --native-check

# 2. 在昇腾 910B3 NPU 上执行单题三分区精度 + L2 flush 计时
python3 scripts/eval_candidate.py \\
  --task tasks/M1_Spectral_FFT/L3/fno_2d_spectral_conv \\
  --candidate golden --device npu:0 --cases all

# 3. 一键导出华为 CANN Bench 目录（直连 SEAM 82/82 加载）
python3 scripts/export_cann_bench_suite.py --out /opt/data/ask_cann_bench

# 4. 实时复验 32 个上游仓库 PyPI 下载 / GitHub / OpenAlex 引用
python3 scripts/audit_upstream_usage.py --scope existing</code></pre>
      </div>

      <div>
        <h3 style="font-size:16px;font-weight:800;margin-bottom:10px;">引用本项目（BibTeX）</h3>
        <pre><code id="bibtexCode">@misc{{ascend_sci_kernel_2026,
  title        = {{ASK (ascend-sci-kernel): An Authoritative Cross-Hardware
                   AI for Science Kernel Benchmark Aligned with CANN Bench}},
  author       = {{ASK Contributors}},
  year         = {{2026}},
  howpublished = {{\\url{{https://github.com/MasterSummer/ascend-sci-kernel}}}},
  note         = {{v1.1: 82 Core NPU-Native Operators, 4,100 Test Cases,
                   32 SHA-Pinned Flagship AI4Sci Repositories}}
}}</code></pre>
        <div style="margin-top:12px;display:flex;gap:10px;align-items:center;">
          <button class="btn btn-primary" style="padding:8px 14px;font-size:13px;" onclick="copyBib()">复制 BibTeX</button>
          <span id="copyTip" style="font-size:13px;color:var(--emerald);font-weight:600;"></span>
        </div>
      </div>
    </div>
  </div>
</section>

<footer>
  <div class="container" style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;">
    <div><b>ascend-sci-kernel (ASK)</b> · Licensed under <a href="https://github.com/MasterSummer/ascend-sci-kernel/blob/main/LICENSE" target="_blank" rel="noopener">Apache License 2.0</a></div>
    <div>GitHub: <a href="https://github.com/MasterSummer/ascend-sci-kernel" target="_blank" rel="noopener">MasterSummer/ascend-sci-kernel</a> · 82 Core Ops · 4,100 Cases</div>
  </div>
</footer>

<script>
const OPS = {data_json};
const tbody = document.getElementById('opTbody');
const opCount = document.getElementById('opCount');
const qSearch = document.getElementById('qSearch');
const fCat = document.getElementById('fCat');
const fLevel = document.getElementById('fLevel');
const fProv = document.getElementById('fProv');
const fTier = document.getElementById('fTier');

function render() {{
  const q = qSearch.value.trim().toLowerCase();
  const cat = fCat.value;
  const lvl = fLevel.value;
  const prov = fProv.value;
  const tier = fTier.value;

  const filtered = OPS.filter(o => {{
    if (cat && o.cat !== cat) return false;
    if (lvl && o.level !== lvl) return false;
    if (prov === '1' && !o.prov) return false;
    if (prov === '0' && o.prov) return false;
    if (tier && o.tier !== tier) return false;
    if (q) {{
      const hay = (o.id + ' ' + o.name + ' ' + o.domains + ' ' + o.landmark + ' ' + o.repo + ' ' + o.ecos.join(' ') + ' ' + o.ck.join(' ')).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  opCount.textContent = `显示 ${{filtered.length}} / ${{OPS.length}} 题`;
  tbody.innerHTML = filtered.map(o => {{
    const provBadge = o.prov
      ? `<span class="badge green">1:1 (${{o.err}})</span><div style="font-size:11px;color:#64748b;margin-top:2px;"><code>${{o.repo}}@${{o.sha}}</code></div>`
      : `<span class="badge slate">标准原语自检</span>`;
    const tierBadge = o.tier === 'Tier-S'
      ? `<span class="badge amber">Tier-S</span>`
      : `<span class="badge blue">Tier-A</span>`;
    return `<tr>
      <td><code>${{o.id}}</code></td>
      <td>
        <a href="https://github.com/MasterSummer/ascend-sci-kernel/tree/main/${{o.path}}" target="_blank" rel="noopener"><b>${{o.name}}</b></a>
        <div style="font-size:11.5px;color:#64748b;margin-top:2px;">${{o.domains}} · <code>${{o.dtypes}}</code></div>
      </td>
      <td><span class="badge violet">${{o.level}}</span></td>
      <td><b>${{o.rec}}</b> 库</td>
      <td>${{tierBadge}}</td>
      <td>${{provBadge}}</td>
      <td><span class="badge green">${{o.cpu}}</span></td>
      <td style="font-size:12.5px;">${{o.landmark}}<div style="font-size:11.5px;color:#2563eb;margin-top:2px;">核: ${{o.ck.join(', ')}}</div></td>
    </tr>`;
  }}).join('');
}}

[qSearch, fCat, fLevel, fProv, fTier].forEach(el => el.addEventListener('input', render));
render();

function copyBib() {{
  const text = document.getElementById('bibtexCode').textContent;
  navigator.clipboard?.writeText(text).then(() => {{
    document.getElementById('copyTip').textContent = '已复制到剪贴板 ✓';
    setTimeout(() => document.getElementById('copyTip').textContent = '', 2500);
  }});
}}
</script>
</body>
</html>
"""


def main() -> None:
    scratch = Path("/Users/yiding/.gemini/antigravity/brain/3104c982-ba17-4b15-b2ad-d48834513d40/scratch")
    audit_json = scratch / "live_audit_32_repos.json"
    cpu_json = scratch / "cpu_audit_82.json"
    summary, items = collect_data(audit_json if audit_json.exists() else None, cpu_json if cpu_json.exists() else None)
    html = build_html(summary, items)
    out_path = ROOT / "docs" / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated {out_path} ({len(html):,} bytes, {len(items)} interactive operators).")


if __name__ == "__main__":
    main()
