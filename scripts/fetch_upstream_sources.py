#!/usr/bin/env python3
"""Fetch pinned upstream `.py` source files defined in `catalog/upstream_models_v1.yaml`.

Downloads each file at its exact 40-char Commit SHA via GitHub raw API (`gh api`)
into `--out` (default: `scratch/upstream_src/` outside git, or any user path),
computes SHA256 hashes, and writes `manifest.json` so every source-grounded
`golden.py` extraction and 1:1 numerical cross-check is 100% reproducible.

Usage:
    python3 scripts/fetch_upstream_sources.py --out /tmp/ask_upstream_src
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

import yaml


def fetch_raw_file(repo: str, sha: str, rel_path: str) -> bytes:
    """Fetch exact blob at pinned commit SHA via `gh api`."""
    endpoint = f"repos/{repo}/contents/{rel_path}?ref={sha}"
    proc = subprocess.run(
        ["gh", "api", "-H", "Accept: application/vnd.github.raw+json", endpoint],
        capture_output=True,
    )
    if proc.returncode == 0 and proc.stdout:
        return proc.stdout
    # Fallback to JSON base64 endpoint if raw fails
    proc2 = subprocess.run(["gh", "api", endpoint, "--jq", ".content"], capture_output=True, text=True)
    if proc2.returncode != 0:
        raise RuntimeError(f"Failed to fetch {repo}@{sha}:{rel_path}: {proc2.stderr.strip()}")
    return base64.b64decode(proc2.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch pinned upstream operator .py sources")
    parser.add_argument(
        "--catalog",
        default="catalog/upstream_models_v1.yaml",
        help="Path to upstream_models_v1.yaml",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for fetched upstream source snapshots",
    )
    parser.add_argument("--repo", default="", help="Optional substring filter on repo name")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.catalog).read_text(encoding="utf-8"))
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = {"fetched": []}
    for entry in cfg["models"]:
        repo = entry["repo"]
        if args.repo and args.repo not in repo:
            continue
        sha = entry["commit_sha"]
        repo_dir = out_root / repo.replace("/", "__") / sha[:12]
        for rel_path in entry["source_files"]:
            dst = repo_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = fetch_raw_file(repo, sha, rel_path)
            dst.write_bytes(data)
            h = hashlib.sha256(data).hexdigest()
            manifest["fetched"].append(
                {
                    "id": entry["id"],
                    "repo": repo,
                    "commit_sha": sha,
                    "source_file": rel_path,
                    "local_path": str(dst),
                    "bytes": len(data),
                    "sha256": h,
                }
            )
            print(f"[OK] {repo}@{sha[:10]}:{rel_path} ({len(data):,} bytes)")

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFetched {len(manifest['fetched'])} upstream files into {out_root}")


if __name__ == "__main__":
    main()
