#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_splits.py
Generate and FREEZE the 100 km spatial block 5-fold x 5-repeat cross-validation
splits across all European LUCAS sites (with random block-grid origin shifts on
repeats 1..4), record exact SHA256, and audit fold balance across all cohorts.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def assign_balanced_block_folds(
    blocks: np.ndarray,
    n_splits: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Assign spatial blocks to n_splits folds greedily (shuffled largest-first) for balanced sizes."""
    uniq, counts = np.unique(blocks, return_counts=True)
    # Shuffle ties randomly, then sort descending by block size
    perm = rng.permutation(len(uniq))
    uniq, counts = uniq[perm], counts[perm]
    order = np.argsort(-counts, kind="mergesort")
    uniq, counts = uniq[order], counts[order]

    fold_totals = np.zeros(n_splits, dtype=np.int64)
    block_to_fold = {}
    for b, c in zip(uniq, counts):
        # Pick fold with smallest current count (random tie-break via tiny jitter)
        f = int(np.argmin(fold_totals))
        block_to_fold[b] = f
        fold_totals[f] += c

    return np.array([block_to_fold[b] for b in blocks], dtype=np.int32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    targets = pd.read_parquet(work_dir / "derived" / "lucas_targets.parquet")
    block_m = float(cfg["spatial_cv"]["block_size_m"])
    n_splits = int(cfg["spatial_cv"]["n_splits"])
    n_repeats = int(cfg["spatial_cv"]["n_repeats"])
    base_seed = int(cfg["seeds"]["splits"])

    xm = targets["x_m"].to_numpy(dtype=np.float64)
    ym = targets["y_m"].to_numpy(dtype=np.float64)

    split_df = pd.DataFrame({"sample_id": targets["sample_id"]})
    repeat_meta = []

    for r in range(n_repeats):
        rng = np.random.default_rng(base_seed + r * 1009)
        if r == 0:
            ox, oy = 0.0, 0.0
        else:
            ox = float(rng.uniform(0.0, block_m))
            oy = float(rng.uniform(0.0, block_m))

        bx = np.floor((xm + ox) / block_m).astype(np.int64)
        by = np.floor((ym + oy) / block_m).astype(np.int64)
        blk_ids = np.array([f"r{r}_{ix}_{iy}" for ix, iy in zip(bx, by)])
        folds = assign_balanced_block_folds(blk_ids, n_splits, rng)

        split_df[f"rep{r}_block"] = blk_ids
        split_df[f"rep{r}_fold"] = folds

        min_mask = targets["is_mineral"].to_numpy()
        socs_mask = targets["has_socs_all"].to_numpy()
        meas_mask = targets["has_socs_measured_bd"].to_numpy()
        repeat_meta.append({
            "repeat": r,
            "offset_x_m": round(ox, 2),
            "offset_y_m": round(oy, 2),
            "n_unique_blocks_all": int(len(np.unique(blk_ids))),
            "n_unique_blocks_mineral": int(len(np.unique(blk_ids[min_mask]))),
            "fold_counts_mineral": np.bincount(folds[min_mask], minlength=n_splits).tolist(),
            "fold_counts_socs_all": np.bincount(folds[socs_mask], minlength=n_splits).tolist(),
            "fold_counts_socs_measured_bd": np.bincount(folds[meas_mask], minlength=n_splits).tolist(),
        })

    out_parquet = work_dir / "splits" / "lucas_spatial_splits.parquet"
    split_df.to_parquet(out_parquet, index=False, compression="snappy")

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "splits_parquet": str(out_parquet),
        "splits_sha256": sha256_file(out_parquet),
        "block_size_m": block_m,
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "base_seed": base_seed,
        "n_samples": int(len(split_df)),
        "repeats": repeat_meta,
    }
    with open(work_dir / "splits" / "splits_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("=== 04_splits frozen ===")
    print(f"SHA256: {manifest['splits_sha256']}")
    for rm in repeat_meta:
        print(f"  rep{rm['repeat']}: blocks={rm['n_unique_blocks_mineral']}, mineral_folds={rm['fold_counts_mineral']}, measBD_folds={rm['fold_counts_socs_measured_bd']}")


if __name__ == "__main__":
    main()
