#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_build_daily.py
Stream daily_observations.jsonl (LUCAS 2018), recompute all 8 bare-soil spectral
indices from raw 10-band Sentinel-2 surface reflectance, evaluate hard-threshold
masks (original 8-index L1-L4 AND published NDVI/NBR2 dual rules), attach
pre-sampling date flags, save compact parquet to ./cache, and audit
reproduction against the original IEEE L1-L4 CSV retention counts.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def compute_8_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact IEEE Eq. (1)-(8) spectral indices from surface reflectance (0-1)."""
    eps = 1e-8
    b2 = df["B2"].to_numpy(dtype=np.float64)
    b3 = df["B3"].to_numpy(dtype=np.float64)
    b4 = df["B4"].to_numpy(dtype=np.float64)
    b8 = df["B8"].to_numpy(dtype=np.float64)
    b11 = df["B11"].to_numpy(dtype=np.float64)
    b12 = df["B12"].to_numpy(dtype=np.float64)

    ndvi = (b8 - b4) / (b8 + b4 + eps)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + eps)
    dbsi = (b11 - b3) / (b11 + b3 + eps) - ndvi
    nbr2 = (b11 - b12) / (b11 + b12 + eps)

    evi_den = b8 + 6.0 * b4 - 7.5 * b2 + 1.0
    evi = np.where(np.abs(evi_den) > 1e-4, 2.5 * (b8 - b4) / evi_den, np.nan)
    evi = np.clip(evi, -2.0, 2.0)

    savi = ((b8 - b4) / (b8 + b4 + 0.5)) * 1.5
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    bi = np.sqrt((b4 ** 2 + b3 ** 2 + b2 ** 2) / 3.0)

    df["NDVI"] = ndvi.astype(np.float32)
    df["BSI"] = bsi.astype(np.float32)
    df["DBSI"] = dbsi.astype(np.float32)
    df["NBR2"] = nbr2.astype(np.float32)
    df["EVI"] = evi.astype(np.float32)
    df["SAVI"] = savi.astype(np.float32)
    df["NDWI"] = ndwi.astype(np.float32)
    df["BI"] = bi.astype(np.float32)
    return df


def eval_rule(df: pd.DataFrame, rule: dict) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for k, val in rule.items():
        if k.endswith("_lt"):
            col = k[:-3]
            mask &= df[col].to_numpy() < val
        elif k.endswith("_le"):
            col = k[:-3]
            mask &= df[col].to_numpy() <= val
        elif k.endswith("_gt"):
            col = k[:-3]
            mask &= df[col].to_numpy() > val
        elif k.endswith("_ge"):
            col = k[:-3]
            mask &= df[col].to_numpy() >= val
        else:
            raise ValueError(f"Unknown rule operator key: {k}")
    return mask


def main() -> None:
    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bands = cfg["bands"]
    d_start = cfg["time_windows"]["lucas_primary_start"]
    d_end = cfg["time_windows"]["lucas_primary_end"]

    # 1. Stream LUCAS daily observations
    rows = []
    jsonl_path = Path(cfg["inputs"]["daily_jsonl"])
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if '"LUCAS:' not in line:
                continue
            r = json.loads(line)
            sid = r["sample_id"]
            if not sid.startswith("LUCAS:"):
                continue
            dt = r["utc_date"]
            if dt < d_start or dt > d_end:
                continue
            rec = {"sample_id": sid, "utc_date": dt}
            valid = True
            for b in bands:
                v = r.get(b)
                if v is None or not np.isfinite(v):
                    valid = False
                    break
                rec[b] = float(v)
            if valid:
                rows.append(rec)

    df = pd.DataFrame(rows)
    for b in bands:
        df[b] = df[b].astype(np.float32)
    df["point_id"] = df["sample_id"].str.replace("LUCAS:", "", regex=False).astype(np.int64)

    # 2. Recompute 8 spectral indices from raw bands
    df = compute_8_indices(df)
    idx_names = cfg["indices"]["names"]
    finite_mask = np.isfinite(df[idx_names].to_numpy()).all(axis=1)
    n_dropped_inf = int((~finite_mask).sum())
    df = df.loc[finite_mask].reset_index(drop=True)

    # 3. Evaluate all hard-threshold rules
    df["pass_C0"] = True
    for rname, rdict in cfg["hard_rules_8index"].items():
        df[f"pass_{rname}"] = eval_rule(df, rdict)
    for rname, rdict in cfg["hard_rules_ndvi_nbr2"].items():
        df[f"pass_{rname}"] = eval_rule(df, rdict)

    # 4. Attach LUCAS survey dates & pre-sampling flag
    atab = pd.read_csv(
        cfg["inputs"]["analysis_table"],
        usecols=["sample_id", "site", "original_id", "sampling_date_raw", "soc_g_kg"],
    )
    atab = atab[atab["site"] == "LUCAS"].copy()
    atab["survey_dt"] = pd.to_datetime(atab["sampling_date_raw"], format="%d-%m-%y", errors="coerce")
    # Fallback parse if any non-standard formats exist
    na_mask = atab["survey_dt"].isna() & atab["sampling_date_raw"].notna()
    if na_mask.any():
        atab.loc[na_mask, "survey_dt"] = pd.to_datetime(atab.loc[na_mask, "sampling_date_raw"], errors="coerce")
    atab["survey_date_str"] = atab["survey_dt"].dt.strftime("%Y-%m-%d")

    sdate_map = atab.set_index("sample_id")["survey_date_str"].to_dict()
    df["survey_date"] = df["sample_id"].map(sdate_map)
    df["is_presampling"] = df["survey_date"].notna() & (df["utc_date"] <= df["survey_date"])

    # 5. Save daily parquet to ./cache
    cache_dir = Path(cfg["project"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = cache_dir / "lucas_daily_8idx.parquet"
    df.to_parquet(out_parquet, index=False, compression="snappy")

    # Save small pointer manifest inside work/derived/
    pointer = {
        "parquet_path": str(out_parquet),
        "n_rows": int(len(df)),
        "n_unique_samples": int(df["sample_id"].nunique()),
        "n_dropped_nonfinite_idx": n_dropped_inf,
        "date_min": str(df["utc_date"].min()),
        "date_max": str(df["utc_date"].max()),
        "presampling_rows": int(df["is_presampling"].sum()),
        "presampling_unique_samples": int(df.loc[df["is_presampling"], "sample_id"].nunique()),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(work_dir / "derived" / "01_daily_pointer.json", "w", encoding="utf-8") as f:
        json.dump(pointer, f, indent=2, ensure_ascii=False)

    # 6. Stage 0 Audit: compare recomputed L1-L4 vs original IEEE CSVs
    orig_dir = Path(cfg["inputs"]["orig_lucas_dir"])
    orig_files = {
        "H1_L1_Best": orig_dir / "LUCAS_MultiIndex_Agriculture_L1_Best_2018.csv",
        "H2_L2_Strict": orig_dir / "LUCAS_MultiIndex_Agriculture_L2_Strict_2018.csv",
        "H3_L3_Moderate": orig_dir / "LUCAS_MultiIndex_Agriculture_L3_Moderate_2018.csv",
        "H4_L4_Relaxed": orig_dir / "LUCAS_MultiIndex_Agriculture_L4_Relaxed_2018.csv",
    }
    orig_l4_pids = set(
        pd.to_numeric(pd.read_csv(orig_files["H4_L4_Relaxed"], usecols=["point_id"])["point_id"], errors="coerce")
        .dropna()
        .astype(np.int64)
    )
    annual_pids = set(df["point_id"].unique())
    overlap_pids = orig_l4_pids & annual_pids

    df_ov = df[df["point_id"].isin(overlap_pids)]

    repro_audit = {
        "full_lucas_n": int(len(annual_pids)),
        "orig_l4_csv_n": int(len(orig_l4_pids)),
        "overlap_n": int(len(overlap_pids)),
        "full_cohort_retention": {},
        "overlap_vs_orig_csv": {},
        "ndvi_nbr2_full_retention": {},
    }

    for rname, fpath in orig_files.items():
        col = f"pass_{rname}"
        full_ret = int(df.groupby("point_id")[col].any().sum())
        repro_audit["full_cohort_retention"][rname] = {
            "n": full_ret,
            "pct": round(100.0 * full_ret / len(annual_pids), 2),
        }
        orig_pids_lvl = set(
            pd.to_numeric(pd.read_csv(fpath, usecols=["point_id"])["point_id"], errors="coerce")
            .dropna()
            .astype(np.int64)
        )
        orig_in_ov = len(orig_pids_lvl & overlap_pids)
        recomp_in_ov = int(df_ov.groupby("point_id")[col].any().sum())
        rel_diff_pct = round(100.0 * (recomp_in_ov - orig_in_ov) / max(orig_in_ov, 1), 2)
        repro_audit["overlap_vs_orig_csv"][rname] = {
            "orig_csv_total_n": int(len(orig_pids_lvl)),
            "orig_in_overlap_n": int(orig_in_ov),
            "recomputed_in_overlap_n": int(recomp_in_ov),
            "rel_diff_pct": rel_diff_pct,
        }

    for rname in cfg["hard_rules_ndvi_nbr2"]:
        col = f"pass_{rname}"
        full_ret = int(df.groupby("point_id")[col].any().sum())
        repro_audit["ndvi_nbr2_full_retention"][rname] = {
            "n": full_ret,
            "pct": round(100.0 * full_ret / len(annual_pids), 2),
        }

    # Check mineral subset (SOC <= 50) retention across all rules
    min_sids = set(atab.loc[atab["soc_g_kg"] <= cfg["targets"]["mineral_soc_cutoff_g_kg"], "sample_id"])
    df_min = df[df["sample_id"].isin(min_sids)]
    repro_audit["mineral_cohort_n"] = int(len(min_sids))
    repro_audit["mineral_retention"] = {}
    for rname in list(cfg["hard_rules_8index"].keys()) + list(cfg["hard_rules_ndvi_nbr2"].keys()) + ["C0"]:
        col = f"pass_{rname}"
        cnt = int(df_min.groupby("sample_id")[col].any().sum())
        repro_audit["mineral_retention"][rname] = {
            "n": cnt,
            "pct": round(100.0 * cnt / len(min_sids), 2),
        }

    with open(work_dir / "results" / "01_daily_repro_audit.json", "w", encoding="utf-8") as f:
        json.dump(repro_audit, f, indent=2, ensure_ascii=False)

    print(f"=== 01_build_daily complete in {time.time() - t0:.1f}s ===")
    print(f"Saved parquet: {out_parquet} ({len(df):,} rows, {df['sample_id'].nunique():,} unique samples)")
    print(f"Pre-sampling valid samples: {pointer['presampling_unique_samples']:,} ({pointer['presampling_rows']:,} obs)")
    print("\n--- Full LUCAS (n=7,335) retention by 8-index L1-L4 ---")
    for k, v in repro_audit["full_cohort_retention"].items():
        print(f"  {k:16s}: {v['n']:4d} ({v['pct']:5.1f}%)")
    print("\n--- Full LUCAS (n=7,335) retention by NDVI/NBR2 rules ---")
    for k, v in repro_audit["ndvi_nbr2_full_retention"].items():
        print(f"  {k:16s}: {v['n']:4d} ({v['pct']:5.1f}%)")
    print("\n--- Overlap reproduction vs original IEEE CSVs (overlap n=" + str(len(overlap_pids)) + ") ---")
    for k, v in repro_audit["overlap_vs_orig_csv"].items():
        print(f"  {k:16s}: orig_csv={v['orig_csv_total_n']:4d} | orig_in_ov={v['orig_in_overlap_n']:4d} | recomp_in_ov={v['recomputed_in_overlap_n']:4d} (diff={v['rel_diff_pct']:+.1f}%)")


if __name__ == "__main__":
    main()
