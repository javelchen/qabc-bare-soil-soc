#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_selection_bias.py
Quantify bare-soil screening selection bias across European LUCAS 2018 croplands (RQ1 & Gate E1):
  1. Retention rates overall, by crop/landcover class, by country, and by bioregion
  2. Retained vs. excluded SOC concentration & SOC stock (all matched + measured BD) shifts + KS & Mann-Whitney tests
  3. Leak-free 5x5 spatial-block out-of-fold retention propensity models (crop + climate + terrain + country)
     -> OOF ROC-AUC (Gate E1 check) and frozen OOF propensity scores for IPW correction in 06_composite_benchmark.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def dist_shift(y: np.ndarray, retained: np.ndarray) -> dict[str, float]:
    yr = y[retained]
    ye = y[~retained]
    out = {
        "n_total": int(len(y)),
        "n_retained": int(len(yr)),
        "n_excluded": int(len(ye)),
        "retention_pct": round(100.0 * len(yr) / max(len(y), 1), 2),
        "mean_all": round(float(np.mean(y)), 4),
        "sd_all": round(float(np.std(y, ddof=1)), 4),
        "mean_retained": round(float(np.mean(yr)), 4) if len(yr) > 0 else float("nan"),
        "sd_retained": round(float(np.std(yr, ddof=1)), 4) if len(yr) > 1 else float("nan"),
        "median_retained": round(float(np.median(yr)), 4) if len(yr) > 0 else float("nan"),
        "mean_excluded": round(float(np.mean(ye)), 4) if len(ye) > 0 else float("nan"),
        "sd_excluded": round(float(np.std(ye, ddof=1)), 4) if len(ye) > 1 else float("nan"),
        "median_excluded": round(float(np.median(ye)), 4) if len(ye) > 0 else float("nan"),
    }
    if len(yr) >= 5 and len(ye) >= 5:
        out["delta_mean_ret_minus_excl"] = round(out["mean_retained"] - out["mean_excluded"], 4)
        out["delta_mean_ret_minus_all"] = round(out["mean_retained"] - out["mean_all"], 4)
        ks = stats.ks_2samp(yr, ye)
        mw = stats.mannwhitneyu(yr, ye, alternative="two-sided")
        out["ks_stat"] = round(float(ks.statistic), 4)
        out["ks_p"] = float(ks.pvalue)
        out["mw_p"] = float(mw.pvalue)
    else:
        out["delta_mean_ret_minus_excl"] = float("nan")
        out["delta_mean_ret_minus_all"] = float("nan")
        out["ks_stat"] = float("nan")
        out["ks_p"] = float("nan")
        out["mw_p"] = float("nan")
    return out


def fit_oof_propensity(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    retained_col: str,
    env_cols: list[str],
    n_repeats: int,
    n_splits: int,
    n_jobs: int,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    """Fit leak-free spatial-CV propensity models (Logistic + LightGBM) predicting retention."""
    y = df[retained_col].to_numpy(dtype=np.int32)
    cat_cols = ["landcover", "country"]
    X_df = df[env_cols + cat_cols].copy()
    for c in cat_cols:
        X_df[c] = X_df[c].astype(str)

    oof_lr = np.zeros((n_repeats, len(df)), dtype=np.float64)
    oof_lgb = np.zeros((n_repeats, len(df)), dtype=np.float64)
    aucs_lr, aucs_lgb = [], []

    for r in range(n_repeats):
        folds = splits[f"rep{r}_fold"].to_numpy()
        for k in range(n_splits):
            tr = folds != k
            te = folds == k
            if len(np.unique(y[tr])) < 2:
                oof_lr[r, te] = y[tr].mean()
                oof_lgb[r, te] = y[tr].mean()
                continue

            pre = ColumnTransformer([
                ("num", StandardScaler(), env_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ])
            lr_pipe = Pipeline([
                ("pre", pre),
                ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed + r * 10 + k)),
            ])
            lr_pipe.fit(X_df.iloc[tr], y[tr])
            oof_lr[r, te] = lr_pipe.predict_proba(X_df.iloc[te])[:, 1]

            # Fit LightGBM on one-hot encoded training matrix (strictly inside fold)
            X_tr_enc = pre.fit_transform(X_df.iloc[tr])
            X_te_enc = pre.transform(X_df.iloc[te])
            lgb = LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed + r * 10 + k,
                n_jobs=n_jobs,
                verbose=-1,
            )
            lgb.fit(X_tr_enc, y[tr])
            oof_lgb[r, te] = lgb.predict_proba(X_te_enc)[:, 1]

        aucs_lr.append(float(roc_auc_score(y, oof_lr[r])))
        aucs_lgb.append(float(roc_auc_score(y, oof_lgb[r])))

    prop_out = pd.DataFrame({"sample_id": df["sample_id"].to_numpy()})
    for r in range(n_repeats):
        prop_out[f"prop_lr_rep{r}"] = oof_lr[r]
        prop_out[f"prop_lgb_rep{r}"] = oof_lgb[r]
    prop_out["prop_lr_mean"] = oof_lr.mean(axis=0)
    prop_out["prop_lgb_mean"] = oof_lgb.mean(axis=0)

    metrics = {
        "auc_lr_mean": round(float(np.mean(aucs_lr)), 4),
        "auc_lr_sd": round(float(np.std(aucs_lr, ddof=1)), 4),
        "auc_lgb_mean": round(float(np.mean(aucs_lgb)), 4),
        "auc_lgb_sd": round(float(np.std(aucs_lgb, ddof=1)), 4),
        "auc_lr_repeats": [round(x, 4) for x in aucs_lr],
        "auc_lgb_repeats": [round(x, 4) for x in aucs_lgb],
    }
    return metrics, prop_out


def main() -> None:
    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    targets = pd.read_parquet(work_dir / "derived" / "lucas_targets.parquet")
    comps = pd.read_parquet(work_dir / "derived" / "lucas_composites.parquet")
    splits = pd.read_parquet(work_dir / "splits" / "lucas_spatial_splits.parquet")

    df = targets.merge(comps, on="sample_id", how="inner").merge(splits, on="sample_id", how="inner")
    df_min = df[df["is_mineral"]].reset_index(drop=True)
    splits_min = df_min[["sample_id"] + [c for c in splits.columns if c != "sample_id"]].copy()

    rules = [
        "H4_L4_Relaxed", "H3_L3_Moderate", "H2_L2_Strict", "H1_L1_Best",
        "N_relaxed", "N_moderate", "N_strict",
    ]
    for r in rules:
        df_min[f"ret_{r}"] = (df_min[f"{r}_nobs"] > 0).astype(np.int32)
        df[f"ret_{r}"] = (df[f"{r}_nobs"] > 0).astype(np.int32)

    env_cols = cfg["env_covariates"]
    n_rep = int(cfg["spatial_cv"]["n_repeats"])
    n_spl = int(cfg["spatial_cv"]["n_splits"])
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["models"])

    results = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "cohorts": {
            "mineral_soc_n": int(len(df_min)),
            "all_soc_n": int(len(df)),
            "mineral_socs_all_n": int(df_min["has_socs_all"].sum()),
            "mineral_socs_measured_bd_n": int(df_min["has_socs_measured_bd"].sum()),
        },
        "rules": {},
    }

    prop_frames = [pd.DataFrame({"sample_id": df_min["sample_id"].to_numpy()})]

    for rule in rules:
        ret_min = df_min[f"ret_{rule}"].to_numpy(dtype=bool)
        ret_all = df[f"ret_{rule}"].to_numpy(dtype=bool)
        socs_mask = df_min["has_socs_all"].to_numpy(dtype=bool)
        meas_mask = df_min["has_socs_measured_bd"].to_numpy(dtype=bool)

        shift_soc_min = dist_shift(df_min["soc_g_kg"].to_numpy(), ret_min)
        shift_soc_all = dist_shift(df["soc_g_kg"].to_numpy(), ret_all)
        shift_socs_all = dist_shift(df_min.loc[socs_mask, "socs_mg_ha"].to_numpy(), ret_min[socs_mask])
        shift_socs_meas = dist_shift(df_min.loc[meas_mask, "socs_mg_ha"].to_numpy(), ret_min[meas_mask])

        prop_metrics, prop_df = fit_oof_propensity(
            df_min, splits_min, f"ret_{rule}", env_cols, n_rep, n_spl, n_jobs, seed
        )
        prop_renamed = prop_df.drop(columns=["sample_id"]).add_prefix(f"{rule}__")
        prop_frames.append(prop_renamed)

        # Gate E1 check for this rule
        e1_auc_ok = max(prop_metrics["auc_lr_mean"], prop_metrics["auc_lgb_mean"]) >= cfg["phase1_gates"]["e1_min_auc"]
        e1_soc_ok = (
            abs(shift_soc_min["delta_mean_ret_minus_excl"]) >= cfg["phase1_gates"]["e1_min_delta_soc_g_kg"]
            and shift_soc_min["ks_p"] < cfg["phase1_gates"]["e1_max_ks_p"]
        )
        e1_socs_ok = (
            abs(shift_socs_all["delta_mean_ret_minus_excl"]) >= cfg["phase1_gates"]["e1_min_delta_socs_mg_ha"]
            and shift_socs_all["ks_p"] < cfg["phase1_gates"]["e1_max_ks_p"]
        )

        results["rules"][rule] = {
            "soc_mineral": shift_soc_min,
            "soc_all_incl_organic": shift_soc_all,
            "socs_mineral_all": shift_socs_all,
            "socs_mineral_measured_bd": shift_socs_meas,
            "propensity": prop_metrics,
            "gate_E1_pass": bool(e1_auc_ok and (e1_soc_ok or e1_socs_ok)),
            "gate_E1_detail": {
                "auc_ge_0.70": bool(e1_auc_ok),
                "soc_delta_ge_1_and_ks_p_lt_0.01": bool(e1_soc_ok),
                "socs_delta_ge_3_and_ks_p_lt_0.01": bool(e1_socs_ok),
            },
        }

    # Save OOF propensity scores for IPW use in 06_composite_benchmark.py
    prop_all_df = pd.concat(prop_frames, axis=1)
    prop_all_df.to_parquet(work_dir / "derived" / "lucas_oof_propensities.parquet", index=False, compression="snappy")

    # Retention tables by crop, country, and bioregion (mineral cohort)
    crop_rows = []
    for lc, grp in df_min.groupby("landcover"):
        row = {
            "landcover": lc,
            "description": str(grp["landcover_description"].iloc[0]),
            "n": int(len(grp)),
            "mean_soc_g_kg": round(float(grp["soc_g_kg"].mean()), 2),
            "mean_socs_mg_ha": round(float(grp["socs_mg_ha"].mean()), 2) if grp["socs_mg_ha"].notna().any() else np.nan,
        }
        for rule in rules:
            row[f"ret_pct_{rule}"] = round(100.0 * float(grp[f"ret_{rule}"].mean()), 1)
        crop_rows.append(row)
    crop_df = pd.DataFrame(crop_rows).sort_values("n", ascending=False)
    crop_df.to_csv(work_dir / "results" / "05_retention_by_crop.csv", index=False, encoding="utf-8-sig")

    ctry_rows = []
    for ct, grp in df_min.groupby("country"):
        row = {
            "country": ct,
            "bioregion": str(grp["bioregion"].iloc[0]),
            "n": int(len(grp)),
            "mean_soc_g_kg": round(float(grp["soc_g_kg"].mean()), 2),
            "mean_socs_mg_ha": round(float(grp["socs_mg_ha"].mean()), 2) if grp["socs_mg_ha"].notna().any() else np.nan,
        }
        for rule in rules:
            row[f"ret_pct_{rule}"] = round(100.0 * float(grp[f"ret_{rule}"].mean()), 1)
        ctry_rows.append(row)
    ctry_df = pd.DataFrame(ctry_rows).sort_values("n", ascending=False)
    ctry_df.to_csv(work_dir / "results" / "05_retention_by_country.csv", index=False, encoding="utf-8-sig")

    bio_rows = []
    for bio, grp in df_min.groupby("bioregion"):
        row = {
            "bioregion": bio,
            "n": int(len(grp)),
            "mean_soc_g_kg": round(float(grp["soc_g_kg"].mean()), 2),
            "mean_socs_mg_ha": round(float(grp["socs_mg_ha"].mean()), 2) if grp["socs_mg_ha"].notna().any() else np.nan,
        }
        for rule in rules:
            row[f"ret_pct_{rule}"] = round(100.0 * float(grp[f"ret_{rule}"].mean()), 1)
        bio_rows.append(row)
    bio_df = pd.DataFrame(bio_rows).sort_values("n", ascending=False)
    bio_df.to_csv(work_dir / "results" / "05_retention_by_bioregion.csv", index=False, encoding="utf-8-sig")

    with open(work_dir / "results" / "05_selection_bias.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"=== 05_selection_bias complete in {time.time() - t0:.1f}s ===")
    print(f"{'Rule':16s} | {'Ret%':>6s} | {'dSOC(R-E)':>9s} | {'KS_p':>9s} | {'dSOCS_all':>9s} | {'dSOCS_mBD':>9s} | {'AUC_LGB':>7s} | {'AUC_LR':>7s} | E1")
    for rule in rules:
        r = results["rules"][rule]
        s1 = r["soc_mineral"]
        s2 = r["socs_mineral_all"]
        s3 = r["socs_mineral_measured_bd"]
        pm = r["propensity"]
        print(
            f"{rule:16s} | {s1['retention_pct']:5.1f}% | {s1['delta_mean_ret_minus_excl']:+9.2f} | "
            f"{s1['ks_p']:9.2e} | {s2['delta_mean_ret_minus_excl']:+9.2f} | "
            f"{s3['delta_mean_ret_minus_excl']:+9.2f} | {pm['auc_lgb_mean']:7.3f} | {pm['auc_lr_mean']:7.3f} | "
            f"{'PASS' if r['gate_E1_pass'] else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
