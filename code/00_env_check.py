#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 0: Environment check, input file SHA256 verification, and metrics unit tests.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import yaml

# Import metrics_lib from same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    work_dir = Path(__file__).resolve().parents[1]
    cfg_path = work_dir / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Verify environment variables
    env_check = {
        "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE"),
        "PYTHONUTF8": os.environ.get("PYTHONUTF8"),
        "TEMP": os.environ.get("TEMP"),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
    }

    # 2. Verify required packages
    req_pkgs = [
        "numpy", "pandas", "scipy", "scikit-learn", "lightgbm",
        "xgboost", "shap", "pyarrow", "pyyaml", "SALib",
        "flaml", "statsmodels", "rasterio", "geopandas", "matplotlib",
    ]
    pkg_versions = {}
    missing = []
    for p in req_pkgs:
        try:
            pkg_versions[p] = md.version(p)
        except md.PackageNotFoundError:
            missing.append(p)

    # 3. Verify input files & record SHA256
    input_hashes = {}
    missing_inputs = []
    for k, p_str in cfg["inputs"].items():
        p = Path(p_str)
        if not p.exists():
            missing_inputs.append(f"{k}: {p_str}")
        elif p.is_file():
            input_hashes[k] = {
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        else:
            files = sorted(p.glob("*.csv"))
            input_hashes[k] = {
                "path": str(p),
                "csv_count": len(files),
                "files": [f.name for f in files],
            }

    # 4. Run metrics_lib unit tests
    metrics_lib.run_unit_tests()

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_sha256": sha256_file(cfg_path),
        "env": env_check,
        "packages": pkg_versions,
        "missing_packages": missing,
        "inputs": input_hashes,
        "missing_inputs": missing_inputs,
        "metrics_unit_tests": "PASSED",
    }

    out_path = work_dir / "results" / "00_env_check.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== Stage 0 Environment & Integrity Check ===")
    print(f"Python: {env_check['python_executable']} ({env_check['python_version']})")
    print(f"Missing packages: {missing}")
    print(f"Missing inputs: {missing_inputs}")
    print(f"Metrics unit tests: PASSED")
    print(f"Config SHA256: {report['config_sha256'][:16]}")
    print(f"Saved report -> {out_path}")

    if missing or missing_inputs:
        sys.exit(1)


if __name__ == "__main__":
    main()
