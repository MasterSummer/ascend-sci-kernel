#!/usr/bin/env python3
"""Audit real-world usage, maintenance vitality, and academic citations of ASK upstream repos.

Queries live public APIs (zero API keys required):
  1. GitHub API (via `gh api` if authenticated, else HTTPS): Stars, Forks, LastPush, Issue/PR count, License
  2. PyPI Stats API (pypistats.org, mirrors excluded): last_month & last_week real downloads
  3. OpenAlex API (api.openalex.org): exact academic paper citation count & citations/year

Classifies every repository with a transparent 4-metric real-world usage tier:
  - T1_HighUsage : PyPI/30d >= 10,000 OR (PyPI/30d >= 3,000 and Issues >= 150) OR OpenAlex cites >= 3,000
  - T2_Active    : PyPI/30d >= 1,500 OR OpenAlex cites >= 1,000 OR (Issues >= 100 and recent push)
  - T3_Niche     : Smaller/emerging domain library (watch list)
  - Stale_Check  : Last push older than 24 months without high downstream usage

Usage:
    python3 scripts/audit_upstream_usage.py --scope existing
    python3 scripts/audit_upstream_usage.py --scope expansion --out-json /tmp/audit.json
    python3 scripts/audit_upstream_usage.py --scope all --out-md /tmp/audit.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _has_gh_auth() -> bool:
    try:
        return subprocess.call(["gh", "auth", "status"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except Exception:
        return False


def _http_get_json(url: str, timeout: int = 12) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ask-upstream-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_github_stats(repo: str, use_gh: bool) -> dict[str, Any]:
    out = {"stars": None, "forks": None, "last_push": None, "issues_total": None, "license": None}
    try:
        if use_gh:
            info = json.loads(
                subprocess.check_output(["gh", "api", f"repos/{repo}"], stderr=subprocess.DEVNULL, text=True, timeout=12)
            )
            latest_issues = json.loads(
                subprocess.check_output(
                    ["gh", "api", f"repos/{repo}/issues?state=all&per_page=1"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=12,
                )
            )
        else:
            info = _http_get_json(f"https://api.github.com/repos/{repo}")
            latest_issues = _http_get_json(f"https://api.github.com/repos/{repo}/issues?state=all&per_page=1")

        out["stars"] = int(info.get("stargazers_count", 0))
        out["forks"] = int(info.get("forks_count", 0))
        out["last_push"] = (info.get("pushed_at") or "")[:10] or None
        out["license"] = (info.get("license") or {}).get("spdx_id") or "None"
        out["issues_total"] = int(latest_issues[0]["number"]) if latest_issues else 0
    except Exception as exc:
        out["gh_error"] = type(exc).__name__
    return out


def fetch_pypi_stats(pkg: str | None) -> dict[str, Any]:
    if not pkg:
        return {"pypi_30d": None, "pypi_7d": None}
    try:
        data = _http_get_json(f"https://pypistats.org/api/packages/{urllib.parse.quote(pkg)}/recent", timeout=10)
        d = data.get("data", {})
        return {
            "pypi_30d": int(d["last_month"]) if "last_month" in d else None,
            "pypi_7d": int(d["last_week"]) if "last_week" in d else None,
        }
    except Exception as exc:
        return {"pypi_30d": None, "pypi_7d": None, "pypi_error": type(exc).__name__}


def fetch_openalex_stats(paper_query: str | None) -> dict[str, Any]:
    if not paper_query:
        return {"citations": None, "pub_year": None, "cites_per_year": None}
    try:
        q = urllib.parse.quote(paper_query)
        url = f"https://api.openalex.org/works?search={q}&per-page=1&mailto=ask-bench@example.com"
        res = _http_get_json(url, timeout=12).get("results", [])
        if not res:
            return {"citations": None, "pub_year": None, "cites_per_year": None}
        w = res[0]
        cites = int(w.get("cited_by_count") or 0)
        yr = int(w.get("publication_year") or dt.date.today().year)
        age = max(1, dt.date.today().year - yr)
        return {
            "citations": cites,
            "pub_year": yr,
            "cites_per_year": round(cites / age, 1),
            "matched_title": w.get("title"),
        }
    except Exception as exc:
        return {"citations": None, "pub_year": None, "cites_per_year": None, "oa_error": type(exc).__name__}


def classify_tier(rec: dict[str, Any]) -> str:
    p30 = rec.get("pypi_30d") or 0
    iss = rec.get("issues_total") or 0
    cites = rec.get("citations") or 0
    cpy = rec.get("cites_per_year") or 0
    stars = rec.get("stars") or 0
    push = rec.get("last_push") or "2000-01-01"
    stale_cutoff = f"{dt.date.today().year - 2}-{dt.date.today().month:02d}-01"

    if p30 >= 10000 or (p30 >= 3000 and iss >= 150) or cites >= 3000 or (stars >= 2000 and cpy >= 400):
        return "T1_HighUsage"
    if p30 >= 1500 or cites >= 1000 or cpy >= 200 or (iss >= 100 and push >= stale_cutoff):
        return "T2_Active"
    if push < stale_cutoff and p30 < 1500 and cites < 1000:
        return "Stale_Check"
    return "T3_Niche"


def load_entries(scope: str) -> list[dict[str, Any]]:
    v1_cfg = yaml.safe_load((ROOT / "catalog" / "upstream_models_v1.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((ROOT / "catalog" / "expansion_candidates_v1_1.yaml").read_text(encoding="utf-8"))
    v1_meta = dict(exp_cfg.get("existing_v1_audit_metadata", {}))
    # Also merge candidate metadata by id or repo so newly promoted v1.1 repos get PyPI & OpenAlex lookups
    by_repo = {c["repo"]: c for c in exp_cfg.get("candidates", [])}
    for c in exp_cfg.get("candidates", []):
        v1_meta.setdefault(c["id"], {"pypi": c.get("pypi"), "paper_query": c.get("paper_query")})

    entries: list[dict[str, Any]] = []
    if scope in ("existing", "all"):
        for m in v1_cfg.get("models", []):
            meta = v1_meta.get(m["id"]) or by_repo.get(m["repo"], {})
            entries.append(
                {
                    "group": "v1.1_Pinned",
                    "id": m["id"],
                    "repo": m["repo"],
                    "pypi": meta.get("pypi"),
                    "paper_query": meta.get("paper_query"),
                    "track": ",".join(m.get("math_categories", [])),
                }
            )
    if scope in ("expansion", "all"):
        for c in exp_cfg.get("candidates", []):
            entries.append(
                {
                    "group": f"v1.1_{c['track']}",
                    "id": c["id"],
                    "repo": c["repo"],
                    "pypi": c.get("pypi"),
                    "paper_query": c.get("paper_query"),
                    "track": c["track"],
                }
            )
    return entries


def format_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# ASK 上游仓库真实使用度与影响力实时审计报告（{dt.date.today().isoformat()}）",
        "",
        "| 分组 | ID | GitHub 仓库 | Stars | Issue/PR | 最近提交 | PyPI 30天下载 | OpenAlex 引用 | 年均引用 | 协议 | 分级判定 |",
        "| :--- | :--- | :--- | --: | --: | :---: | --: | --: | --: | :---: | :---: |",
    ]
    for r in rows:
        stars = f"{r['stars']:,}" if r.get("stars") is not None else "-"
        iss = f"{r['issues_total']:,}" if r.get("issues_total") is not None else "-"
        push = r.get("last_push") or "-"
        p30 = f"{r['pypi_30d']:,}" if r.get("pypi_30d") is not None else "-"
        cites = f"{r['citations']:,}" if r.get("citations") is not None else "-"
        cpy = f"{r['cites_per_year']:.0f}" if r.get("cites_per_year") is not None else "-"
        lic = r.get("license") or "-"
        lines.append(
            f"| `{r['group']}` | `{r['id']}` | `{r['repo']}` | {stars} | {iss} | {push} | {p30} | {cites} | {cpy} | {lic} | **{r['tier']}** |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit real-world usage & academic citations of ASK upstream repos")
    parser.add_argument("--scope", choices=["existing", "expansion", "all"], default="all")
    parser.add_argument("--filter", type=str, default="", help="Optional substring filter on id or repo")
    parser.add_argument("--skip-openalex", action="store_true", help="Skip OpenAlex citation lookup for faster runs")
    parser.add_argument("--skip-github", action="store_true", help="Skip GitHub API lookup")
    parser.add_argument("--out-json", type=str, default="", help="Optional JSON output path")
    parser.add_argument("--out-md", type=str, default="", help="Optional Markdown report output path")
    args = parser.parse_args()

    use_gh = _has_gh_auth()
    entries = load_entries(args.scope)
    if args.filter:
        entries = [e for e in entries if args.filter.lower() in (e["id"] + " " + e["repo"]).lower()]

    if not entries:
        print("No matching entries.", file=sys.stderr)
        sys.exit(1)

    print(f"Auditing {len(entries)} repositories (scope={args.scope}, gh_cli={use_gh})...")
    rows: list[dict[str, Any]] = []
    for e in entries:
        rec = dict(e)
        if not args.skip_github:
            rec.update(fetch_github_stats(e["repo"], use_gh=use_gh))
        rec.update(fetch_pypi_stats(e.get("pypi")))
        if not args.skip_openalex:
            rec.update(fetch_openalex_stats(e.get("paper_query")))
        rec["tier"] = classify_tier(rec)
        rows.append(rec)

        p30 = f"{rec['pypi_30d']:,}" if rec.get("pypi_30d") is not None else "-"
        cites = f"{rec['citations']:,}" if rec.get("citations") is not None else "-"
        stars = f"{rec['stars']:,}" if rec.get("stars") is not None else "-"
        print(
            f"  [{rec['tier']:12s}] {rec['id']:28s} | {stars:>7s}★ | PyPI/30d={p30:>10s} | cites={cites:>7s} | push={rec.get('last_push') or '-'}"
        )
        time.sleep(0.15)

    md = format_markdown(rows)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report to {args.out_md}")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
