#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_composites.py
Build all parameter-free, per-pixel Sentinel-2 bare-soil composites directly from
./cache\lucas_daily_8idx.parquet:
  - C0_Clear (median of all clear dates)
  - H1_L1_Best, H2_L2_Strict, H3_L3_Moderate, H4_L4_Relaxed (median of passing dates)
  - N_strict, N_moderate, N_relaxed (median of NDVI/NBR2 passing dates)
  - PB_SCMaP (mean of dates passing N_moderate, SCMaP-style baseline)
  - HF_primary (H1 -> H2 -> H3 -> H4 -> C0)
  - HF_ndvi_nbr2 (N_strict -> N_moderate -> N_relaxed -> C0)
  - HF_moderate_first (H3 -> H4 -> C0)
  - Pre-sampling sensitivity composites (C0_presamp, HF_primary_presamp)

Note: BP and QABC(tau) depend on training-fold quantile normalization and weighting,
so they are strictly fitted inside each training fold via qabc_engine.py (ZERO leakage!).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def build_rule_composite(
    daily_df: pd.DataFrame,
    pass_col: str,
    bands: list[str],
    agg: str = "median",
    prefix: str = "",
) -> pd.DataFrame:
    sub = daily_df.loc[daily_df[pass_col], ["sample_id"] + bands]
    grp = sub.groupby("sample_id", sort=False)
    if agg == "median":
        comp = grp[bands].median()
    elif agg == "mean":
        comp = grp[bands].mean()
    else:
        raise ValueError(agg)
    counts = grp.size().rename(f"{prefix}_nobs")
    comp.columns = [f"{prefix}_{b}" for b in bands]
    out = pd.concat([counts, comp], axis=1)
    return out


def build_fallback(
    all_sids: pd.Index,
    composites_map: dict[str, pd.DataFrame],
    order: list[str],
    bands: list[str],
    out_prefix: str,
) -> pd.DataFrame:
    res = pd.DataFrame(index=all_sids)
    for b in bands:
        res[f"{out_prefix}_{b}"] = np.nan
    res[f"{out_prefix}_tier"] = ""
    res[f"{out_prefix}_nobs"] = 0

    for tier_name in order:
        cdf = composites_map[tier_name]
        need = res[f"{out_prefix}_{bands[0]}"].isna()
        avail = res.index.isin(cdf.index)
        take_idx = res.index[need & avail]
        if len(take_idx) == 0:
            continue
        for b in bands:
            res.loc[take_idx, f"{out_prefix}_{b}"] = cdf.loc[take_idx, f"{tier_name}_{b}"].to_numpy()
        res.loc[take_idx, f"{out_prefix}_tier"] = tier_name
        res.loc[take_idx, f"{out_prefix}_nobs"] = cdf.loc[take_idx, f"{tier_name}_nobs"].to_numpy()
    return res


def main() -> None:
    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bands = cfg["bands"]
    cache_dir = Path(cfg["project"]["cache_dir"])
    daily_df = pd.read_parquet(cache_dir / "lucas_daily_8idx.parquet")
    all_sids = pd.Index(sorted(daily_df["sample_id"].unique()), name="sample_id")

    # 1. Parameter-free rule composites (full 2018 window)
    rule_specs = [
        ("C0_Clear", "pass_C0", "median"),
        ("H1_L1_Best", "pass_H1_L1_Best", "median"),
        ("H2_L2_Strict", "pass_H2_L2_Strict", "median"),
        ("H3_L3_Moderate", "pass_H3_L3_Moderate", "median"),
        ("H4_L4_Relaxed", "pass_H4_L4_Relaxed", "median"),
        ("N_strict", "pass_N_strict", "median"),
        ("N_moderate", "pass_N_moderate", "median"),
        ("N_relaxed", "pass_N_relaxed", "median"),
        ("PB_SCMaP", "pass_N_moderate", "mean"),
    ]

    comp_map: dict[str, pd.DataFrame] = {}
    frames = []
    for name, pcol, agg in rule_specs:
        c = build_rule_composite(daily_df, pcol, bands, agg=agg, prefix=name)
        comp_map[name] = c
        c_full = c.reindex(all_sids)
        c_full[f"{name}_nobs"] = c_full[f"{name}_nobs"].fillna(0).astype(np.int32)
        frames.append(c_full)

    # 2. Pre-registered fallback hierarchies (100% coverage over all_sids)
    fb_specs = [
        ("HF_primary", cfg["fallback"]["primary"]),
        ("HF_ndvi_nbr2", cfg["fallback"]["alt_ndvi_nbr2"]),
        ("HF_moderate_first", cfg["fallback"]["alt_moderate_first"]),
    ]
    fb_summaries = {}
    for fb_name, order in fb_specs:
        fb_df = build_fallback(all_sids, comp_map, order, bands, fb_name)
        frames.append(fb_df)
        fb_summaries[fb_name] = fb_df[f"{fb_name}_tier"].value_counts().to_dict()

    # 3. Pre-sampling sensitivity composites (utc_date <= survey_date)
    daily_pre = daily_df.loc[daily_df["is_presampling"]].copy()
    pre_map = {}
    for name, pcol in [
        ("C0_Clear", "pass_C0"),
        ("H1_L1_Best", "pass_H1_L1_Best"),
        ("H2_L2_Strict", "pass_H2_L2_Strict"),
        ("H3_L3_Moderate", "pass_H3_L3_Moderate"),
        ("H4_L4_Relaxed", "pass_H4_L4_Relaxed"),
    ]:
        pre_map[name] = build_rule_composite(daily_pre, pcol, bands, agg="median", prefix=name)

    c0_pre = pre_map["C0_Clear"].reindex(all_sids)
    c0_pre.columns = [col.replace("C0_Clear_", "C0_presamp_") for col in c0_pre.columns]
    c0_pre["C0_presamp_nobs"] = c0_pre["C0_presamp_nobs"].fillna(0).astype(np.int32)
    frames.append(c0_pre)

    hf_pre = build_fallback(all_sids, pre_map, cfg["fallback"]["primary"], bands, "HF_presamp")
    frames.append(hf_pre)

    out_df = pd.concat(frames, axis=1).reset_index()
    out_path = work_dir / "derived" / "lucas_composites.parquet"
    out_df.to_parquet(out_path, index=False, compression="snappy")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_samples": int(len(out_df)),
        "n_columns": int(out_df.shape[1]),
        "fallback_tier_counts": fb_summaries,
        "presampling_nonnull_C0": int(out_df["C0_presamp_B2"].notna().sum()),
        "presampling_tier_counts": hf_pre["HF_presamp_tier"].value_counts().to_dict(),
    }
    with open(work_dir / "results" / "02_composites_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"=== 02_composites complete in {time.time() - t0:.1f}s ===")
    print(f"Saved {out_path} ({len(out_df):,} rows x {out_df.shape[1]} cols)")
    for fb_name, counts in fb_summaries.items():
        print(f"  {fb_name}: {counts}")


if __name__ == "__main__":
    main()
