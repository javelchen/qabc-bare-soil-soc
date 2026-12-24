#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
19_tau_ablation_and_pixel_cases.py
Two targeted supplementary analyses addressing methodological completeness:
  1. Fixed-tau vs. fold-tuned adaptive-tau* ablation (Table S20) across the exact
     8-point temperature grid {0.01, 0.03, 0.07, 0.15, 0.30, 0.60, 1.50, 5.00}
     on frozen 5x5 100-km spatial-block CV (SOC concentration SpecOnly & Spec+Env,
     and SOC stock Spec+Env; both QABC and QABC+Q).
  2. Real-pixel mechanism case study (for Fig. S6): selects two contrasting
     European LUCAS 2018 mineral cropland pixels (one intensively tilled low-SOC
     annual field passing H1/N-strict vs. one humid high-SOC field failing hard
     thresholds) and extracts daily bareness scores S_t, softmax weights w_{i,t},
     effective averaged scene counts N_eff = exp(H_w ln T_i), and composite
     10-band Sentinel-2 spectra across C0, BP, HF, and QABC.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib
import qabc_engine
from importlib import import_module

bench06 = import_module("06_composite_benchmark")

BAND_WAVELENGTHS_NM = [490, 560, 665, 705, 740, 783, 842, 865, 1610, 2190]


def run_fixed_tau_suite(
    suite_name: str,
    df_sub: pd.DataFrame,
    target_col: str,
    packed: qabc_engine.DailyPacked,
    env_cols: list[str],
    tau_grid: list[float],
    n_repeats: int,
    n_splits: int,
    n_jobs: int,
    seed: int,
    include_env: bool,
    adaptive_json_path: Path,
) -> dict:
    """Evaluate every fixed tau on the exact same 5x5 spatial CV folds as adaptive QABC/QABC+Q."""
    t0 = time.time()
    n = len(df_sub)
    y = df_sub[target_col].to_numpy(dtype=np.float64)
    sids = df_sub["sample_id"].to_numpy()
    sid_idx = np.array([packed.sid_to_idx[s] for s in sids], dtype=np.int32)
    emat = df_sub[env_cols].to_numpy(dtype=np.float64) if include_env else None

    oof = {
        mode: {tau: np.full((n_repeats, n), np.nan, dtype=np.float64) for tau in tau_grid}
        for mode in ("QABC", "QABC+Q")
    }
    neff_vals = {tau: [] for tau in tau_grid}

    for r in range(n_repeats):
        folds = df_sub[f"rep{r}_fold"].to_numpy()
        blocks = df_sub[f"rep{r}_block"].to_numpy()
        for k in range(n_splits):
            tr = folds != k
            te = folds == k
            train_sids = set(sids[tr])
            lo, span = qabc_engine.fit_normalizer(packed, train_sids)
            z_all = qabc_engine.transform_indices_01(packed, lo, span)
            rmask_tr = packed.row_mask_for_sids(train_sids)
            weights = qabc_engine.fit_weights(z_all[rmask_tr], method="literature")

            for tau in tau_grid:
                res_q = qabc_engine.compute_qabc_and_bp(packed, z_all, weights, tau=tau, compute_bp=False)
                b_sub = res_q["bands"][sid_idx]
                i_sub, _ = qabc_engine.derive_spectral_indices_from_bands(b_sub)
                q_sub = res_q["q_meta"][sid_idx]
                if r == 0:
                    n_obs_te = q_sub[te, 0]
                    hw_te = q_sub[te, 3]
                    neff_te = np.exp(hw_te * np.log(np.maximum(n_obs_te, 1.0)))
                    neff_vals[tau].append(float(np.median(neff_te)))

                if include_env:
                    x_noq = np.hstack([b_sub, i_sub, emat])
                    x_withq = np.hstack([b_sub, i_sub, emat, q_sub])
                else:
                    x_noq = np.hstack([b_sub, i_sub])
                    x_withq = np.hstack([b_sub, i_sub, q_sub])

                oof["QABC"][tau][r, te], _ = bench06.fit_predict_lgb(
                    x_noq[tr], y[tr], blocks[tr], x_noq[te],
                    n_jobs=n_jobs, seed=seed + r * 31 + k, tune_inner=True,
                )
                oof["QABC+Q"][tau][r, te], _ = bench06.fit_predict_lgb(
                    x_withq[tr], y[tr], blocks[tr], x_withq[te],
                    n_jobs=n_jobs, seed=seed + r * 31 + k, tune_inner=True,
                )
        print(f"  [{suite_name}] repeat {r+1}/{n_repeats} done ({time.time()-t0:.1f}s)", flush=True)

    # Load locked adaptive results so adaptive rows match Table 3 identically
    j_adapt = json.loads(adaptive_json_path.read_text(encoding="utf-8"))["cohort_B_full"]

    out = {"suite": suite_name, "n": int(n), "modes": {}}
    for mode in ("QABC", "QABC+Q"):
        fixed_rows = {}
        for tau in tau_grid:
            rep_ms = [metrics_lib.regression_metrics(y, oof[mode][tau][r]) for r in range(n_repeats)]
            oof_mean = np.nanmean(oof[mode][tau], axis=0)
            s = bench06.summarize_repeats(y, oof[mode][tau], oof_mean, rep_ms)
            fixed_rows[str(tau)] = {
                "tau": float(tau),
                "median_neff": round(float(np.mean(neff_vals[tau])), 2),
                "rep_mae_mean": round(float(s["mae_rep_mean"]), 4),
                "rep_mae_sd": round(float(s["mae_rep_sd"]), 4),
                "oof_mae": round(float(s["mean_oof_metrics"]["mae"]), 4),
                "oof_rmse": round(float(s["mean_oof_metrics"]["rmse"]), 4),
                "oof_r2": round(float(s["mean_oof_metrics"]["r2"]), 4),
                "oof_ccc": round(float(s["mean_oof_metrics"]["ccc"]), 4),
            }
        ad = j_adapt[mode]
        out["modes"][mode] = {
            "fixed": fixed_rows,
            "adaptive": {
                "median_tau": float(ad["median_tau"]),
                "chosen_taus": ad["chosen_taus"],
                "rep_mae_mean": round(float(ad["mae_rep_mean"]), 4),
                "rep_mae_sd": round(float(ad["mae_rep_sd"]), 4),
                "oof_mae": round(float(ad["mean_oof_metrics"]["mae"]), 4),
                "oof_rmse": round(float(ad["mean_oof_metrics"]["rmse"]), 4),
                "oof_r2": round(float(ad["mean_oof_metrics"]["r2"]), 4),
                "oof_ccc": round(float(ad["mean_oof_metrics"]["ccc"]), 4),
            },
        }
    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out


def extract_pixel_mechanism_cases(
    df_min: pd.DataFrame,
    daily_df: pd.DataFrame,
    packed: qabc_engine.DailyPacked,
    cfg: dict,
) -> dict:
    """Select two contrasting real LUCAS mineral cropland pixels for Fig. S6."""
    all_sids = set(df_min["sample_id"].to_numpy())
    lo, span = qabc_engine.fit_normalizer(packed, all_sids)
    z_all = qabc_engine.transform_indices_01(packed, lo, span)
    weights = qabc_engine.LIT_WEIGHTS.copy()

    # Compute daily scores S_t
    scores = z_all @ weights
    if np.any(packed.is_water):
        scores = np.where(packed.is_water, 0.0, scores)

    daily_sorted = daily_df.sort_values(["sample_id", "utc_date"]).reset_index(drop=True)
    daily_sorted["S_t"] = scores

    # Per-sample summary for candidate screening
    g = daily_sorted.groupby("sample_id", sort=False).agg(
        n_obs=("S_t", "size"),
        s_max=("S_t", "max"),
        s_min=("S_t", "min"),
        s_mean=("S_t", "mean"),
        s_std=("S_t", "std"),
        ndvi_min=("NDVI", "min"),
        ndvi_max=("NDVI", "max"),
        nbr2_min=("NBR2", "min"),
    ).reset_index()

    cand = df_min.merge(g, on="sample_id", how="inner")

    # Case A: Intensively tilled annual arable field, low-moderate SOC (8-13 g/kg),
    # 20-32 clear obs, crisp bare peak (S_max >= 0.86, strong seasonal contrast s_max - s_min >= 0.55),
    # passes H1 (>=2 dates) and N-strict (>=3 dates).
    c_a = cand[
        (cand["H1_L1_Best_nobs"] >= 2)
        & (cand["N_strict_nobs"] >= 3)
        & (cand["n_obs"].between(20, 35))
        & (cand["soc_g_kg"].between(8.0, 14.0))
        & (cand["s_max"] >= 0.80)
        & ((cand["s_max"] - cand["s_min"]) >= 0.45)
        & (cand["ndvi_max"] >= 0.55)
        & (cand["bioregion"].isin(["Central_Continental", "Eastern_Pannonian"]))
    ].copy()
    if len(c_a) == 0:
        c_a = cand[
            (cand["H1_L1_Best_nobs"] >= 1)
            & (cand["N_strict_nobs"] >= 2)
            & (cand["n_obs"].between(18, 40))
            & (cand["soc_g_kg"].between(7.0, 15.0))
        ].copy()
    c_a["rank_score"] = (c_a["s_max"] - c_a["s_mean"]) * 2.0 + (c_a["ndvi_max"] - c_a["ndvi_min"])
    row_a = c_a.sort_values("rank_score", ascending=False).iloc[0]

    # Case B: Humid/cool carbon-rich cropland (SOC 28-42 g/kg), fails ALL hard rules (H1=0, H2=0, N_strict=0,
    # HF_primary_tier == 'C0_Clear' or 'H4_L4_Relaxed'), 18-32 clear obs, moderate near-bare window (s_max 0.45-0.78)
    # with clear seasonal variability so QABC separates near-bare dates from green peak dates.
    c_b = cand[
        (cand["H1_L1_Best_nobs"] == 0)
        & (cand["H2_L2_Strict_nobs"] == 0)
        & (cand["N_strict_nobs"] == 0)
        & (cand["HF_primary_tier"] == "C0_Clear")
        & (cand["n_obs"].between(18, 32))
        & (cand["soc_g_kg"].between(26.0, 42.0))
        & (cand["s_max"].between(0.42, 0.78))
        & ((cand["s_max"] - cand["s_min"]) >= 0.25)
        & (cand["bioregion"].isin(["Atlantic_West", "Boreal_Nordic"]))
    ].copy()
    if len(c_b) == 0:
        c_b = cand[
            (cand["H1_L1_Best_nobs"] == 0)
            & (cand["H2_L2_Strict_nobs"] == 0)
            & (cand["N_strict_nobs"] == 0)
            & (cand["HF_primary_tier"].isin(["C0_Clear", "H4_L4_Relaxed"]))
            & (cand["n_obs"].between(16, 35))
            & (cand["soc_g_kg"].between(25.0, 42.0))
        ].copy()
    c_b["rank_score"] = (c_b["s_max"] - c_b["s_min"]) + 0.02 * c_b["soc_g_kg"]
    row_b = c_b.sort_values("rank_score", ascending=False).iloc[0]

    bands = cfg["bands"]
    cases = {}
    for key, row in [("case_A_tilled_lowSOC", row_a), ("case_B_humid_highSOC", row_b)]:
        sid = row["sample_id"]
        sub_d = daily_sorted[daily_sorted["sample_id"] == sid].copy().reset_index(drop=True)
        dates = pd.to_datetime(sub_d["utc_date"])
        doy = dates.dt.dayofyear.to_numpy().tolist()
        st = sub_d["S_t"].to_numpy(dtype=np.float64)
        T_i = len(st)

        # Compute softmax weights & spectra at tau = 0.03 (Spec+Env median), 0.15 (SpecOnly QABC+Q median), and 0.60
        tau_profiles = {}
        for tau in (0.03, 0.15, 0.60):
            logits = (st - np.max(st)) / tau
            w = np.exp(np.clip(logits, -500.0, 0.0))
            w = w / np.sum(w)
            raw_ent = float(-np.sum(np.where(w > 1e-15, w * np.log(w), 0.0)))
            hw = raw_ent / np.log(T_i) if T_i > 1 else 0.0
            n_eff = float(np.exp(raw_ent))
            spec = (w[:, None] * sub_d[bands].to_numpy(dtype=np.float64)).sum(axis=0)
            tau_profiles[str(tau)] = {
                "weights": [round(float(x), 5) for x in w],
                "H_w": round(hw, 4),
                "N_eff": round(n_eff, 2),
                "spectrum": [round(float(x), 5) for x in spec],
            }

        # Reference composite spectra: C0 (median), BP (argmax S_t), HF (from lucas_composites)
        b_mat = sub_d[bands].to_numpy(dtype=np.float64)
        spec_c0 = np.median(b_mat, axis=0)
        bp_idx = int(np.argmax(st))
        spec_bp = b_mat[bp_idx]
        spec_hf = np.array([float(row[f"HF_primary_{b}"]) for b in bands], dtype=np.float64)

        # Identify which dates pass N-strict and H1
        pass_nstrict = (
            (sub_d["NDVI"] > -0.10) & (sub_d["NDVI"] < 0.15)
            & (sub_d["NBR2"] > -0.10) & (sub_d["NBR2"] < 0.05)
        ).to_numpy().tolist()
        pass_h1 = (
            (sub_d["NDVI"] < 0.15) & (sub_d["BSI"] > 0.10) & (sub_d["DBSI"] > 0.00)
            & (sub_d["BI"] > 0.15) & (sub_d["NBR2"] < 0.05) & (sub_d["EVI"] < 0.10)
            & (sub_d["SAVI"] < 0.12) & (sub_d["NDWI"] < -0.05)
        ).to_numpy().tolist()

        cases[key] = {
            "sample_id": str(sid),
            "country": str(row["country"]),
            "bioregion": str(row["bioregion"]),
            "landcover": str(row["landcover"]),
            "landcover_description": str(row["landcover_description"]),
            "soc_g_kg": round(float(row["soc_g_kg"]), 2),
            "T_i": int(T_i),
            "S_max": round(float(np.max(st)), 3),
            "S_mean": round(float(np.mean(st)), 3),
            "H1_nobs": int(row["H1_L1_Best_nobs"]),
            "H2_nobs": int(row["H2_L2_Strict_nobs"]),
            "N_strict_nobs": int(row["N_strict_nobs"]),
            "HF_tier": str(row["HF_primary_tier"]),
            "utc_dates": sub_d["utc_date"].astype(str).tolist(),
            "doy": doy,
            "S_t": [round(float(x), 4) for x in st],
            "NDVI": [round(float(x), 4) for x in sub_d["NDVI"].to_numpy()],
            "NBR2": [round(float(x), 4) for x in sub_d["NBR2"].to_numpy()],
            "pass_nstrict": pass_nstrict,
            "pass_h1": pass_h1,
            "bp_idx": bp_idx,
            "tau_profiles": tau_profiles,
            "spectra": {
                "wavelengths_nm": BAND_WAVELENGTHS_NM,
                "bands": bands,
                "C0": [round(float(x), 5) for x in spec_c0],
                "BP": [round(float(x), 5) for x in spec_bp],
                "HF": [round(float(x), 5) for x in spec_hf],
            },
        }
        print(
            f"  Selected {key}: {sid} | {row['country']} ({row['bioregion']}) | "
            f"{row['landcover_description']} | SOC={row['soc_g_kg']:.2f} g/kg | "
            f"T={T_i}, S_max={np.max(st):.3f}, H1={int(row['H1_L1_Best_nobs'])}, "
            f"N-strict={int(row['N_strict_nobs'])}, HF_tier={row['HF_primary_tier']} | "
            f"N_eff(0.03)={tau_profiles['0.03']['N_eff']}, N_eff(0.15)={tau_profiles['0.15']['N_eff']}"
        )
    return cases


def main() -> None:
    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    targets = pd.read_parquet(work_dir / "derived" / "lucas_targets.parquet")
    comps = pd.read_parquet(work_dir / "derived" / "lucas_composites.parquet")
    splits = pd.read_parquet(work_dir / "splits" / "lucas_spatial_splits.parquet")
    daily_df = pd.read_parquet(Path(cfg["project"]["cache_dir"]) / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)

    df_all = targets.merge(comps, on="sample_id", how="inner").merge(splits, on="sample_id", how="inner")
    df_min = df_all[df_all["is_mineral"]].reset_index(drop=True)
    df_socs_all = df_min[df_min["has_socs_all"]].reset_index(drop=True)

    env_cols = cfg["env_covariates"]
    tau_grid = [float(x) for x in cfg["qabc"]["tau_grid"]]
    n_rep = int(cfg["spatial_cv"]["n_repeats"])
    n_spl = int(cfg["spatial_cv"]["n_splits"])
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["models"])

    print(">>> Part 1: Extracting contrasting real-pixel mechanism cases (Fig. S6) ...", flush=True)
    cases = extract_pixel_mechanism_cases(df_min, daily_df, packed, cfg)

    print("\n>>> Part 2: Running fixed-tau vs. fold-tuned adaptive-tau* ablation (Table S20) ...", flush=True)
    ablation = {}
    specs = [
        ("soc_conc_SpecOnly", df_min, "soc_g_kg", False, work_dir / "results" / "06_suite_soc_conc_SpecOnly.json"),
        ("soc_conc_SpecEnv", df_min, "soc_g_kg", True, work_dir / "results" / "06_suite_soc_conc_SpecEnv.json"),
        ("socs_all_SpecEnv", df_socs_all, "socs_mg_ha", True, work_dir / "results" / "06_suite_socs_all_SpecEnv.json"),
    ]
    for sname, sdf, tcol, inc_env, jpath in specs:
        ablation[sname] = run_fixed_tau_suite(
            sname, sdf, tcol, packed, env_cols, tau_grid, n_rep, n_spl, n_jobs, seed, inc_env, jpath
        )

    # Save full JSON
    res = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "tau_grid": tau_grid,
        "pixel_cases": cases,
        "tau_ablation": ablation,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = work_dir / "results" / "19_tau_ablation_and_pixel_cases.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export publication-ready TableS20_tau_ablation.csv
    rows = []
    suite_labels = {
        "soc_conc_SpecOnly": "SOC conc. (SpecOnly, n = 7,158; g kg⁻¹)",
        "soc_conc_SpecEnv": "SOC conc. (Spec+Env, n = 7,158; g kg⁻¹)",
        "socs_all_SpecEnv": "SOC stock (Spec+Env, n = 6,128; Mg C ha⁻¹)",
    }
    for sname in ("soc_conc_SpecOnly", "soc_conc_SpecEnv", "socs_all_SpecEnv"):
        s_obj = ablation[sname]
        for mode in ("QABC", "QABC+Q"):
            m_obj = s_obj["modes"][mode]
            # Fixed taus
            for tau in tau_grid:
                r = m_obj["fixed"][str(tau)]
                rows.append({
                    "Suite": suite_labels[sname],
                    "Composite": mode,
                    "Temperature τ": f"Fixed τ = {tau:.2f}",
                    "Median N_eff": f"{r['median_neff']:.2f}",
                    "Rep MAE (Mean ± SD)": f"{r['rep_mae_mean']:.3f} ± {r['rep_mae_sd']:.3f}",
                    "OOF MAE": f"{r['oof_mae']:.3f}",
                    "OOF RMSE": f"{r['oof_rmse']:.3f}",
                    "OOF R²": f"{r['oof_r2']:.3f}",
                    "OOF CCC": f"{r['oof_ccc']:.3f}",
                })
            # Adaptive fold-tuned tau*
            ad = m_obj["adaptive"]
            rows.append({
                "Suite": suite_labels[sname],
                "Composite": mode,
                "Temperature τ": f"Adaptive τ* (med. {ad['median_tau']:.2f})",
                "Median N_eff": "Adaptive",
                "Rep MAE (Mean ± SD)": f"{ad['rep_mae_mean']:.3f} ± {ad['rep_mae_sd']:.3f}",
                "OOF MAE": f"{ad['oof_mae']:.3f}",
                "OOF RMSE": f"{ad['oof_rmse']:.3f}",
                "OOF R²": f"{ad['oof_r2']:.3f}",
                "OOF CCC": f"{ad['oof_ccc']:.3f}",
            })
    df_t20 = pd.DataFrame(rows)
    out_csv = work_dir / "tables" / "TableS20_tau_ablation.csv"
    df_t20.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n=== COMPLETE in {res['total_elapsed_sec']}s ===")
    print(f"Saved JSON: {out_json}")
    print(f"Saved CSV:  {out_csv} ({len(df_t20)} rows)")


if __name__ == "__main__":
    main()
