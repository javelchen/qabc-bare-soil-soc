#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_build_manifest.py
Generates work/results/run_manifest.json recording SHA256 hashes, file sizes,
modification timestamps, and key headline metrics for all frozen splits and Stage 1-2 outputs.
"""
from __future__ import annotations


import os
import hashlib
import json
from datetime import datetime
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parents[1]
RES_DIR = WORK_DIR / "results"
SPLITS_DIR = WORK_DIR / "splits"
CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def meta(path: Path) -> dict:
    st = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(st.st_size),
        "modified_at": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        "sha256": sha256_file(path),
    }


def main() -> None:
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": meta(WORK_DIR / "config.yaml") if (WORK_DIR / "config.yaml").exists() else None,
        "splits": {},
        "gee_cache_parquets": {},
        "results": {},
    }
    for p in sorted(SPLITS_DIR.glob("*.parquet")):
        manifest["splits"][p.name] = meta(p)
    for p in sorted(CACHE_DIR.glob("*.parquet")):
        manifest["gee_cache_parquets"][p.name] = meta(p)
    for p in sorted(RES_DIR.iterdir()):
        if p.is_file() and p.suffix in (".json", ".csv") and p.name != "run_manifest.json":
            manifest["results"][p.name] = meta(p)

    out_p = RES_DIR / "run_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_p} ({len(manifest['results'])} result files, {len(manifest['gee_cache_parquets'])} cache parquets)")


if __name__ == "__main__":
    main()
