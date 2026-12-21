#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_targets.py
Assemble the master European LUCAS 2018 target and environmental covariate table:
  - SOC concentration (g kg^-1): all (n=7,335) and mineral croplands (<= 50 g kg^-1)
  - 0-20 cm SOC stock (Mg C ha^-1) from LUCAS_SOIL_2018_BD_SOCS_Local-RFFRFS.csv,
    explicitly preserving BD source ('Measurement' vs 'Local-Prediction') to enable
    zero-PTF-circularity sensitivity analysis on measured bulk density sites only.
  - Also attaches T-PTF4 stock for cross-check and assigns European biogeographic/climate zones.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# Standard European climatic/biogeographic country grouping (6 major zones for Leave-Region-Out)
COUNTRY_TO_BIOREGION = {
    # Mediterranean
    "ES": "Mediterranean", "PT": "Mediterranean", "IT": "Mediterranean",
    "EL": "Mediterranean", "CY": "Mediterranean", "MT": "Mediterranean",
    "HR": "Mediterranean",
    # Atlantic / Maritime Western
    "FR": "Atlantic_West", "UK": "Atlantic_West", "IE": "Atlantic_West",
    "BE": "Atlantic_West", "NL": "Atlantic_West", "LU": "Atlantic_West",
    # Central Continental
    "DE": "Central_Continental", "AT": "Central_Continental",
    "CZ": "Central_Continental", "SK": "Central_Continental",
    "SI": "Central_Continental", "CH": "Central_Continental",
    # Eastern Continental / Pannonian-Steppic
    "PL": "Eastern_Pannonian", "HU": "Eastern_Pannonian",
    "RO": "Eastern_Pannonian", "BG": "Eastern_Pannonian",
    # Boreal / Baltic-Nordic
    "SE": "Boreal_Nordic", "FI": "Boreal_Nordic", "DK": "Boreal_Nordic",
    "EE": "Boreal_Nordic", "LV": "Boreal_Nordic", "LT": "Boreal_Nordic",
}


def main() -> None:
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env_cols = cfg["env_covariates"]
    base_cols = [
        "sample_id", "site", "original_id", "soc_g_kg",
        "longitude", "latitude", "x_m", "y_m", "projected_epsg",
        "country", "landcover", "landcover_description", "sampling_date_raw",
    ] + env_cols

    atab = pd.read_csv(cfg["inputs"]["analysis_table"], usecols=base_cols)
    lucas = atab[atab["site"] == "LUCAS"].copy().reset_index(drop=True)
    lucas["point_id"] = pd.to_numeric(lucas["original_id"], errors="coerce").astype(np.int64)
    lucas["bioregion"] = lucas["country"].map(COUNTRY_TO_BIOREGION).fillna("Other")

    # Merge official LUCAS 2018 BD & SOCS (Local-RFFRFS)
    bd1 = pd.read_csv(cfg["inputs"]["lucas_bd_local_rffrfs"])
    bd1 = bd1.rename(columns={
        "POINTID": "point_id",
        "Bdfine (g cm-3)": "bd_fine_g_cm3",
        "SOCS (kg cm-2)": "socs_kg_m2_raw",
        "coarse_vol": "coarse_vol_frac",
        "BDfine  method ": "bd_method",
    })
    bd1["point_id"] = pd.to_numeric(bd1["point_id"], errors="coerce").astype(np.int64)
    bd1["socs_mg_ha"] = bd1["socs_kg_m2_raw"] * float(cfg["targets"]["socs_unit_multiplier_to_mg_ha"])

    # Merge T-PTF4 for cross-check
    bd2 = pd.read_csv(cfg["inputs"]["lucas_bd_tptf4"])
    socs_col2 = [c for c in bd2.columns if "SOCS" in c][0]
    bd2 = bd2.rename(columns={"POINTID": "point_id", socs_col2: "socs_tptf4_kg_m2"})
    bd2["point_id"] = pd.to_numeric(bd2["point_id"], errors="coerce").astype(np.int64)
    bd2["socs_tptf4_mg_ha"] = bd2["socs_tptf4_kg_m2"] * float(cfg["targets"]["socs_unit_multiplier_to_mg_ha"])

    df = lucas.merge(
        bd1[["point_id", "bd_fine_g_cm3", "coarse_vol_frac", "socs_mg_ha", "bd_method"]],
        on="point_id",
        how="left",
    ).merge(
        bd2[["point_id", "socs_tptf4_mg_ha"]],
        on="point_id",
        how="left",
    )

    # Physics check on matched rows
    matched = df["socs_mg_ha"].notna()
    calc_mg_ha = (
        df.loc[matched, "soc_g_kg"]
        * df.loc[matched, "bd_fine_g_cm3"]
        * 20.0
        * (1.0 - df.loc[matched, "coarse_vol_frac"])
        * 0.1
    )
    abs_diff = np.abs(calc_mg_ha - df.loc[matched, "socs_mg_ha"])

    # Clean eligibility flags
    env_complete = df[env_cols].notna().all(axis=1)
    cutoff = float(cfg["targets"]["mineral_soc_cutoff_g_kg"])
    df["env_complete"] = env_complete
    df["is_mineral"] = (df["soc_g_kg"] <= cutoff) & df["soc_g_kg"].notna() & env_complete
    df["has_socs_all"] = df["is_mineral"] & df["socs_mg_ha"].notna()
    df["has_socs_measured_bd"] = df["has_socs_all"] & (df["bd_method"] == "Measurement")
    df["has_socs_ptf_bd"] = df["has_socs_all"] & (df["bd_method"] != "Measurement")

    out_path = work_dir / "derived" / "lucas_targets.parquet"
    df.to_parquet(out_path, index=False, compression="snappy")

    # Summary stats
    def stats_dict(s: pd.Series) -> dict:
        s = s.dropna()
        return {
            "n": int(len(s)),
            "mean": round(float(s.mean()), 3),
            "sd": round(float(s.std(ddof=1)), 3),
            "median": round(float(s.median()), 3),
            "iqr": round(float(s.quantile(0.75) - s.quantile(0.25)), 3),
            "min": round(float(s.min()), 3),
            "max": round(float(s.max()), 3),
        }

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_lucas_n": int(len(df)),
        "env_complete_n": int(env_complete.sum()),
        "mineral_soc_n": int(df["is_mineral"].sum()),
        "socs_all_mineral_n": int(df["has_socs_all"].sum()),
        "socs_measured_bd_mineral_n": int(df["has_socs_measured_bd"].sum()),
        "socs_ptf_bd_mineral_n": int(df["has_socs_ptf_bd"].sum()),
        "socs_physics_check_median_abs_diff_mg_ha": round(float(abs_diff.median()), 6),
        "socs_physics_check_max_abs_diff_mg_ha": round(float(abs_diff.max()), 6),
        "bd_soc_corr_measured_mineral": round(
            float(df.loc[df["has_socs_measured_bd"], "soc_g_kg"].corr(df.loc[df["has_socs_measured_bd"], "bd_fine_g_cm3"])), 4
        ),
        "bd_soc_corr_ptf_mineral": round(
            float(df.loc[df["has_socs_ptf_bd"], "soc_g_kg"].corr(df.loc[df["has_socs_ptf_bd"], "bd_fine_g_cm3"])), 4
        ),
        "socs_rffrfs_vs_tptf4_corr": round(
            float(df.loc[df["has_socs_all"], "socs_mg_ha"].corr(df.loc[df["has_socs_all"], "socs_tptf4_mg_ha"])), 5
        ),
        "bioregion_counts_mineral": df.loc[df["is_mineral"], "bioregion"].value_counts().to_dict(),
        "distributions": {
            "soc_all": stats_dict(df["soc_g_kg"]),
            "soc_mineral": stats_dict(df.loc[df["is_mineral"], "soc_g_kg"]),
            "socs_all_mineral": stats_dict(df.loc[df["has_socs_all"], "socs_mg_ha"]),
            "socs_measured_bd_mineral": stats_dict(df.loc[df["has_socs_measured_bd"], "socs_mg_ha"]),
        },
    }
    with open(work_dir / "results" / "03_targets_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== 03_targets complete ===")
    print(f"Total LUCAS={summary['total_lucas_n']}, Mineral(<=50, env ok)={summary['mineral_soc_n']}")
    print(f"Mineral SOCS matched={summary['socs_all_mineral_n']} (Measured BD={summary['socs_measured_bd_mineral_n']}, PTF BD={summary['socs_ptf_bd_mineral_n']})")
    print(f"SOC-BD corr: Measured={summary['bd_soc_corr_measured_mineral']:+.3f} vs Local-RFFRFS PTF={summary['bd_soc_corr_ptf_mineral']:+.3f}")
    print(f"SOCS formula check median abs diff={summary['socs_physics_check_median_abs_diff_mg_ha']} Mg/ha")
    print(f"Bioregions (mineral): {summary['bioregion_counts_mineral']}")


if __name__ == "__main__":
    main()
