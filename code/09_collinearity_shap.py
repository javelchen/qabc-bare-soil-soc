#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_collinearity_shap.py
Stage 2 Multicollinearity Diagnostics, Strictly Nested 4-Tier VIF Ablation,
SHAP Rank Stability (Kendall's tau), and Grouped Physical SHAP Interpretation
(Section 4.7, Reviewer 1 #1 & #2, Reviewer 2 #4):
  1. Full 38x38 Pearson correlation matrix (with exact physical names + hierarchical order) -> Fig. S1
  2. 4-tier strictly nested collinearity ablation (All_38, Corr<0.95, VIF<10, VIF<5)
     pruned strictly inside each outer training fold (5 repeats x 5 spatial folds):
     - Outer spatial CV accuracy (MAE, RMSE, R2, CCC)
     - TreeExplainer SHAP rank stability across folds (mean pairwise Kendall's tau + top-10 Jaccard)
  3. Full per-sample OOF TreeExplainer SHAP values + grouped contributions
     (Optical Bands, Bare-Soil Indices, Quality Metadata Q, Climate, Topography) -> Fig. 7
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import yaml
from lightgbm import LGBMRegressor
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib
import qabc_engine


# Clean publication-ready physical labels for every single predictor (zero 'Feature_0' opacity!)
PRETTY_NAMES = {
    "B2": "S2 B2 (Blue, 490 nm)",
    "B3": "S2 B3 (Green, 560 nm)",
    "B4": "S2 B4 (Red, 665 nm)",
    "B5": "S2 B5 (RE1, 705 nm)",
    "B6": "S2 B6 (RE2, 740 nm)",
    "B7": "S2 B7 (RE3, 783 nm)",
    "B8": "S2 B8 (NIR, 842 nm)",
    "B8A": "S2 B8A (NIR-n, 865 nm)",
    "B11": "S2 B11 (SWIR1, 1610 nm)",
    "B12": "S2 B12 (SWIR2, 2190 nm)",
    "comp_NDVI": "NDVI (comp.)",
    "comp_BSI": "BSI (comp.)",
    "comp_DBSI": "DBSI (comp.)",
    "comp_NBR2": "NBR2 (comp.)",
    "comp_EVI": "EVI (comp.)",
    "comp_SAVI": "SAVI (comp.)",
    "comp_NDWI": "NDWI (comp.)",
    "comp_BI": "BI (comp.)",
    "DSM_m": "Elevation (DSM)",
    "DSM_slope_deg": "Slope",
    "wc_MAP_mm": "MAP (BIO12)",
    "wc_MAT_C": "MAT (BIO1)",
    "wc_MDR_C": "Mean Diurnal Range (BIO2)",
    "wc_bio4_catalog_index": "Temp. Seasonality (BIO4)",
    "wc_dryquarter_mm": "Precip. Driest Q. (BIO17)",
    "wc_isothermality_pct": "Isothermality (BIO3)",
    "wc_maxwarm_C": "Max Temp. Warmest M. (BIO5)",
    "wc_mincold_C": "Min Temp. Coldest M. (BIO6)",
    "wc_precip_cv": "Precip. Seasonality (BIO15)",
    "wc_temp_range_C": "Temp. Annual Range (BIO7)",
    "wc_wetquarter_mm": "Precip. Wettest Q. (BIO16)",
    "q_n_obs": "Clear Obs. Count (N_obs)",
    "q_S_max": "Max Bare-Soil Score (S_max)",
    "q_S_mean": "Mean Bare-Soil Score (S_mean)",
    "q_H_w": "Weight Entropy (H_w)",
    "q_min_NDVI": "Annual Min NDVI",
    "q_min_NBR2": "Annual Min NBR2",
    "q_max_BSI": "Annual Max BSI",
}

FEATURE_GROUPS = {
    "Optical Bands": qabc_engine.BAND_NAMES,
    "Composite Indices": [f"comp_{x}" for x in qabc_engine.INDEX_NAMES],
    "Quality Metadata (Q)": ["q_n_obs", "q_S_max", "q_S_mean", "q_H_w", "q_min_NDVI", "q_min_NBR2", "q_max_BSI"],
    "Topography": ["DSM_m", "DSM_slope_deg"],
    "Climate": [
        "wc_MAP_mm", "wc_MAT_C", "wc_MDR_C", "wc_bio4_catalog_index",
        "wc_dryquarter_mm", "wc_isothermality_pct", "wc_maxwarm_C", "wc_mincold_C",
        "wc_precip_cv", "wc_temp_range_C", "wc_wetquarter_mm",
    ],
}


def compute_vif_vector(X: np.ndarray) -> np.ndarray:
    """Fast exact VIF from inverse correlation matrix (with tiny ridge fallback if singular)."""
    std = np.std(X, axis=0)
    valid = std > 1e-12
    vifs = np.full(X.shape[1], np.inf, dtype=np.float64)
    if valid.sum() < 2:
        vifs[valid] = 1.0
        return vifs
    R = np.corrcoef(X[:, valid], rowvar=False)
    R = np.nan_to_num(R, nan=0.0)
    try:
        inv_R = np.linalg.inv(R)
        v = np.diag(inv_R)
    except np.linalg.LinAlgError:
        inv_R = np.linalg.pinv(R + 1e-8 * np.eye(R.shape[0]))
        v = np.diag(inv_R)
    vifs[valid] = np.where(v > 0, v, np.inf)
    return vifs


def select_features_by_tier(X_tr: np.ndarray, y_tr: np.ndarray, tier: str) -> np.ndarray:
    """Strictly inside-training-fold collinearity pruning returning boolean keep mask."""
    p = X_tr.shape[1]
    keep = np.ones(p, dtype=bool)
    if tier == "All_38":
        return keep

    # Target correlation magnitude for tie-breaking (strictly training fold)
    y_c = y_tr - np.mean(y_tr)
    X_c = X_tr - np.mean(X_tr, axis=0, keepdims=True)
    denom = np.sqrt(np.sum(X_c ** 2, axis=0) * np.sum(y_c ** 2)) + 1e-12
    abs_r_y = np.abs((X_c.T @ y_c) / denom)

    if tier == "Corr_lt_0.95":
        R = np.abs(np.corrcoef(X_tr, rowvar=False))
        np.fill_diagonal(R, 0.0)
        while True:
            idx_k = np.where(keep)[0]
            sub_R = R[np.ix_(idx_k, idx_k)]
            max_r = float(sub_R.max()) if sub_R.size else 0.0
            if max_r < 0.95:
                break
            i_loc, j_loc = np.unravel_index(np.argmax(sub_R), sub_R.shape)
            gi, gj = idx_k[i_loc], idx_k[j_loc]
            drop = gi if abs_r_y[gi] < abs_r_y[gj] else gj
            keep[drop] = False
        return keep

    thresh = 10.0 if tier == "VIF_lt_10" else 5.0
    # First remove near-exact duplicates (|r| >= 0.999) so correlation matrix is well-conditioned
    R = np.abs(np.corrcoef(X_tr, rowvar=False))
    np.fill_diagonal(R, 0.0)
    while True:
        idx_k = np.where(keep)[0]
        if len(idx_k) <= 2:
            break
        sub_R = R[np.ix_(idx_k, idx_k)]
        if sub_R.max() < 0.999:
            break
        i_loc, j_loc = np.unravel_index(np.argmax(sub_R), sub_R.shape)
        gi, gj = idx_k[i_loc], idx_k[j_loc]
        keep[gi if abs_r_y[gi] < abs_r_y[gj] else gj] = False

    # Iterative VIF pruning
    while keep.sum() > 2:
        idx_k = np.where(keep)[0]
        vifs = compute_vif_vector(X_tr[:, idx_k])
        max_pos = int(np.argmax(vifs))
        if vifs[max_pos] < thresh:
            break
        keep[idx_k[max_pos]] = False
    return keep


def run_collinearity_and_shap_for_target(
    tkey: str,
    df_sub: pd.DataFrame,
    tcol: str,
    packed: qabc_engine.DailyPacked,
    cfg: dict,
    work_dir: Path,
    tau_fixed: float,
) -> dict:
    t0 = time.time()
    env_cols = cfg["env_covariates"]
    n_rep = int(cfg["spatial_cv"]["n_repeats"])
    n_spl = int(cfg["spatial_cv"]["n_splits"])
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["models"])
    n_boot = int(cfg["bootstrap"]["n_resamples"])
    boot_seed = int(cfg["seeds"]["bootstrap"])

    df_sub = df_sub.reset_index(drop=True)
    y = df_sub[tcol].to_numpy(dtype=np.float64)
    sids = df_sub["sample_id"].to_numpy()
    sid_idx = np.array([packed.sid_to_idx[s] for s in sids], dtype=np.int32)
    emat = df_sub[env_cols].to_numpy(dtype=np.float64)
    blocks_rep0 = df_sub["rep0_block"].to_numpy()

    feat_names = (
        qabc_engine.BAND_NAMES
        + [f"comp_{x}" for x in qabc_engine.INDEX_NAMES]
        + env_cols
        + ["q_n_obs", "q_S_max", "q_S_mean", "q_H_w", "q_min_NDVI", "q_min_NBR2", "q_max_BSI"]
    )
    p_tot = len(feat_names)

    # Full-cohort descriptive correlation matrix (for Fig. S1; purely unsupervised descriptive check)
    lo_all, sp_all = qabc_engine.fit_normalizer(packed, set(sids))
    z_desc = qabc_engine.transform_indices_01(packed, lo_all, sp_all)
    w_lit = qabc_engine.fit_weights(z_desc[~packed.is_water], method="literature")
    res_desc = qabc_engine.compute_qabc_and_bp(packed, z_desc, w_lit, tau=tau_fixed, compute_bp=False)
    b_desc = res_desc["bands"][sid_idx]
    i_desc, _ = qabc_engine.derive_spectral_indices_from_bands(b_desc)
    q_desc = res_desc["q_meta"][sid_idx]
    X_desc = np.hstack([b_desc, i_desc, emat, q_desc])

    corr_df = pd.DataFrame(np.corrcoef(X_desc, rowvar=False), index=feat_names, columns=feat_names)
    dist_mat = np.clip(1.0 - np.abs(corr_df.to_numpy()), 0.0, 2.0)
    dist_mat = 0.5 * (dist_mat + dist_mat.T)
    np.fill_diagonal(dist_mat, 0.0)
    order = leaves_list(linkage(squareform(dist_mat), method="average"))
    ordered_names = [feat_names[i] for i in order]
    corr_df.loc[ordered_names, ordered_names].to_csv(
        work_dir / "results" / f"09_pearson_corr_{tkey}.csv", encoding="utf-8-sig"
    )
    vifs_all_desc = compute_vif_vector(X_desc)

    tiers = ["All_38", "Corr_lt_0.95", "VIF_lt_10", "VIF_lt_5"]
    oofs = {t: np.full((n_rep, len(y)), np.nan, dtype=np.float64) for t in tiers}
    rep_metrics = {t: [] for t in tiers}
    n_kept_list = {t: [] for t in tiers}
    max_vif_kept = {t: [] for t in tiers}
    fold_shap_imp_rep0 = {t: [] for t in tiers}
    oof_shap_all38_rep0 = np.zeros((len(y), p_tot), dtype=np.float64)
    oof_X_all38_rep0 = np.zeros((len(y), p_tot), dtype=np.float64)
    oof_shap_vif5_rep0 = np.full((len(y), p_tot), np.nan, dtype=np.float64)
    oof_X_vif5_rep0 = np.full((len(y), p_tot), np.nan, dtype=np.float64)

    for r in range(n_rep):
        folds = df_sub[f"rep{r}_fold"].to_numpy()
        for k in range(n_spl):
            tr = folds != k
            te = folds == k
            train_sids = set(sids[tr])
            lo, span = qabc_engine.fit_normalizer(packed, train_sids)
            z_all = qabc_engine.transform_indices_01(packed, lo, span)
            w = qabc_engine.fit_weights(z_all[packed.row_mask_for_sids(train_sids) & (~packed.is_water)], method="literature")
            res_q = qabc_engine.compute_qabc_and_bp(packed, z_all, w, tau=tau_fixed, compute_bp=False)
            b_sub = res_q["bands"][sid_idx]
            i_sub, _ = qabc_engine.derive_spectral_indices_from_bands(b_sub)
            q_sub = res_q["q_meta"][sid_idx]
            X = np.hstack([b_sub, i_sub, emat, q_sub])

            for tier in tiers:
                keep = select_features_by_tier(X[tr], y[tr], tier)
                n_kept_list[tier].append(int(keep.sum()))
                vk = compute_vif_vector(X[tr][:, keep])
                max_vif_kept[tier].append(float(np.max(vk[np.isfinite(vk)])))

                m = LGBMRegressor(
                    n_estimators=240, learning_rate=0.05, num_leaves=31, min_child_samples=25,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    reg_alpha=0.1, reg_lambda=1.0, random_state=seed + r * 31 + k, n_jobs=n_jobs, verbose=-1
                )
                m.fit(X[tr][:, keep], y[tr])
                oofs[tier][r, te] = m.predict(X[te][:, keep])

                # Compute TreeExplainer SHAP on outer test fold for Repeat 0
                if r == 0:
                    exp = shap.TreeExplainer(m)
                    sv = np.asarray(exp.shap_values(X[te][:, keep]), dtype=np.float64)
                    full_imp = np.zeros(p_tot, dtype=np.float64)
                    full_imp[keep] = np.mean(np.abs(sv), axis=0)
                    fold_shap_imp_rep0[tier].append((keep.copy(), full_imp))
                    if tier == "All_38":
                        oof_shap_all38_rep0[te] = sv
                        oof_X_all38_rep0[te] = X[te]
                    elif tier == "VIF_lt_5":
                        idx_k = np.where(keep)[0]
                        oof_shap_vif5_rep0[np.ix_(te, idx_k)] = sv
                        oof_X_vif5_rep0[np.ix_(te, idx_k)] = X[np.ix_(te, idx_k)]

        for tier in tiers:
            rep_metrics[tier].append(metrics_lib.regression_metrics(y, oofs[tier][r]))

    # Compute SHAP rank stability (pairwise Kendall tau across the 5 folds on shared retained features + top-10 Jaccard)
    tier_summary = {}
    oof_means = {t: np.nanmean(oofs[t], axis=0) for t in tiers}
    for tier in tiers:
        taus = []
        jacc10 = []
        f_list = fold_shap_imp_rep0[tier]
        for (ka, ia), (kb, ib) in combinations(f_list, 2):
            shared = ka & kb
            if shared.sum() >= 3:
                taus.append(float(stats.kendalltau(ia[shared], ib[shared]).statistic))
            top_a = set(np.argsort(-ia)[: min(10, int(ka.sum()))])
            top_b = set(np.argsort(-ib)[: min(10, int(kb.sum()))])
            jacc10.append(len(top_a & top_b) / max(len(top_a | top_b), 1))

        # Most frequently retained features across folds
        keep_freq = np.mean([k_arr.astype(float) for k_arr, _ in f_list], axis=0)
        retained_names_rep0 = [feat_names[i] for i in range(p_tot) if keep_freq[i] >= 0.6]

        tier_summary[tier] = {
            "n_features_mean": round(float(np.mean(n_kept_list[tier])), 1),
            "n_features_min": int(np.min(n_kept_list[tier])),
            "n_features_max": int(np.max(n_kept_list[tier])),
            "max_vif_after_pruning_median": round(float(np.median(max_vif_kept[tier])), 2),
            "mae_rep_mean": round(float(np.mean([rm["mae"] for rm in rep_metrics[tier]])), 4),
            "mae_rep_sd": round(float(np.std([rm["mae"] for rm in rep_metrics[tier]], ddof=1)), 4),
            "rmse_rep_mean": round(float(np.mean([rm["rmse"] for rm in rep_metrics[tier]])), 4),
            "r2_rep_mean": round(float(np.mean([rm["r2"] for rm in rep_metrics[tier]])), 4),
            "ccc_rep_mean": round(float(np.mean([rm["ccc"] for rm in rep_metrics[tier]])), 4),
            "mean_oof_metrics": {
                k: round(float(v), 4) if isinstance(v, float) else v
                for k, v in metrics_lib.regression_metrics(y, oof_means[tier]).items()
                if k in ("r2", "rmse", "mae", "ccc", "bias")
            },
            "shap_rank_kendall_tau_mean": round(float(np.mean(taus)), 4) if taus else float("nan"),
            "shap_rank_kendall_tau_sd": round(float(np.std(taus, ddof=1)), 4) if len(taus) > 1 else 0.0,
            "shap_top10_jaccard_mean": round(float(np.mean(jacc10)), 4),
            "retained_features_ge60pct": retained_names_rep0,
        }

    # Paired bootstrap of pruned tiers vs All_38
    paired_vs_all = {}
    for idx_t, tier in enumerate(["Corr_lt_0.95", "VIF_lt_10", "VIF_lt_5"]):
        paired_vs_all[tier] = {
            "mae": metrics_lib.spatial_block_paired_bootstrap(
                y, oof_means[tier], oof_means["All_38"], blocks_rep0, "mae", n_boot, seed=boot_seed + idx_t
            ),
            "r2": metrics_lib.spatial_block_paired_bootstrap(
                y, oof_means[tier], oof_means["All_38"], blocks_rep0, "r2", n_boot, seed=boot_seed + 50 + idx_t
            ),
        }

    # Global SHAP importance table (All_38, rep0 OOF) + grouped contributions
    mean_abs_shap = np.mean(np.abs(oof_shap_all38_rep0), axis=0)
    tot_shap = float(np.sum(mean_abs_shap))
    shap_rows = []
    for i, nm in enumerate(feat_names):
        grp = next((g for g, cols in FEATURE_GROUPS.items() if nm in cols), "Other")
        shap_rows.append({
            "feature": nm,
            "pretty_name": PRETTY_NAMES.get(nm, nm),
            "group": grp,
            "mean_abs_shap": round(float(mean_abs_shap[i]), 5),
            "pct_total_shap": round(100.0 * float(mean_abs_shap[i]) / max(tot_shap, 1e-12), 2),
            "vif_all38": round(float(vifs_all_desc[i]), 2) if np.isfinite(vifs_all_desc[i]) else None,
        })
    shap_imp_df = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False)
    shap_imp_df.to_csv(work_dir / "results" / f"09_shap_importance_{tkey}.csv", index=False, encoding="utf-8-sig")

    group_shap = shap_imp_df.groupby("group")[["mean_abs_shap", "pct_total_shap"]].sum().round(3).to_dict(orient="index")

    # Save per-sample OOF SHAP & feature values (both All_38 and collinearity-controlled VIF < 5!)
    shap_parquet = pd.DataFrame(oof_shap_all38_rep0, columns=[f"shap_{c}" for c in feat_names])
    feat_parquet = pd.DataFrame(oof_X_all38_rep0, columns=[f"val_{c}" for c in feat_names])
    full_shap_df = pd.concat([pd.DataFrame({"sample_id": sids, tcol: y}), shap_parquet, feat_parquet], axis=1)
    full_shap_df.to_parquet(work_dir / "derived" / f"09_oof_shap_{tkey}.parquet", index=False)

    # VIF < 5 importance table (consensus features retained in >= 60% of folds) + OOF SHAP parquet
    keep_freq_v5 = np.mean([k_arr.astype(float) for k_arr, _ in fold_shap_imp_rep0["VIF_lt_5"]], axis=0)
    v5_idxs = [i for i in range(p_tot) if keep_freq_v5[i] >= 0.6]
    v5_vifs_desc = compute_vif_vector(X_desc[:, v5_idxs]) if len(v5_idxs) >= 2 else np.ones(len(v5_idxs))
    v5_vif_map = {v5_idxs[j]: round(float(v5_vifs_desc[j]), 2) for j in range(len(v5_idxs))}
    mean_abs_v5 = np.array([float(np.nanmean(np.abs(oof_shap_vif5_rep0[:, i]))) if i in v5_idxs else 0.0 for i in range(p_tot)])
    tot_v5 = float(np.sum(mean_abs_v5))
    v5_rows = []
    for i in v5_idxs:
        nm = feat_names[i]
        grp = next((g for g, cols in FEATURE_GROUPS.items() if nm in cols), "Other")
        v5_rows.append({
            "feature": nm,
            "pretty_name": PRETTY_NAMES.get(nm, nm),
            "group": grp,
            "retain_freq": round(float(keep_freq_v5[i]), 2),
            "mean_abs_shap": round(float(mean_abs_v5[i]), 5),
            "pct_total_shap": round(100.0 * float(mean_abs_v5[i]) / max(tot_v5, 1e-12), 2),
            "vif_in_vif5": v5_vif_map.get(i),
        })
    v5_imp_df = pd.DataFrame(v5_rows).sort_values("mean_abs_shap", ascending=False)
    v5_imp_df.to_csv(work_dir / "results" / f"09_shap_importance_vif5_{tkey}.csv", index=False, encoding="utf-8-sig")
    group_shap_v5 = v5_imp_df.groupby("group")[["mean_abs_shap", "pct_total_shap"]].sum().round(3).to_dict(orient="index")

    v5_shap_df = pd.concat([
        pd.DataFrame({"sample_id": sids, tcol: y}),
        pd.DataFrame(oof_shap_vif5_rep0[:, v5_idxs], columns=[f"shap_{feat_names[i]}" for i in v5_idxs]),
        pd.DataFrame(oof_X_vif5_rep0[:, v5_idxs], columns=[f"val_{feat_names[i]}" for i in v5_idxs]),
    ], axis=1)
    v5_shap_df.to_parquet(work_dir / "derived" / f"09_oof_shap_vif5_{tkey}.parquet", index=False)

    return {
        "target_key": tkey,
        "n": int(len(y)),
        "tau_fixed": float(tau_fixed),
        "n_predictors_vif_gt_10_in_All38": int(np.sum(vifs_all_desc > 10.0)),
        "max_vif_in_All38": round(float(np.max(vifs_all_desc[np.isfinite(vifs_all_desc)])), 1),
        "vif_ablation": tier_summary,
        "paired_vs_All38": paired_vs_all,
        "group_shap_contributions": group_shap,
        "top15_shap": shap_imp_df.head(15).to_dict(orient="records"),
        "group_shap_contributions_vif5": group_shap_v5,
        "top_shap_vif5": v5_imp_df.to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tau_soc, tau_socs = 0.03, 0.07
    bp = work_dir / "results" / "06_composite_benchmark.json"
    if bp.exists():
        with open(bp, "r", encoding="utf-8") as f:
            bjson = json.load(f)
        tau_soc = float(bjson["suites"]["soc_conc_SpecEnv"]["cohort_B_full"]["QABC+Q"].get("median_tau", 0.03))
        tau_socs = float(bjson["suites"]["socs_all_SpecEnv"]["cohort_B_full"]["QABC+Q"].get("median_tau", 0.07))

    targets = pd.read_parquet(work_dir / "derived" / "lucas_targets.parquet")
    splits = pd.read_parquet(work_dir / "splits" / "lucas_spatial_splits.parquet")
    daily_df = pd.read_parquet(Path(cfg["project"]["cache_dir"]) / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)

    df_all = targets.merge(splits, on="sample_id", how="inner")
    df_min = df_all[df_all["is_mineral"]].reset_index(drop=True)
    df_socs = df_min[df_min["has_socs_all"]].reset_index(drop=True)

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "targets": {}}
    for tkey, sdf, tcol, tau_f in [
        ("soc_conc", df_min, "soc_g_kg", tau_soc),
        ("socs_all", df_socs, "socs_mg_ha", tau_socs),
    ]:
        print(f"\n>>> Running 09_collinearity_shap for {tkey} (n={len(sdf)}, tau={tau_f}) ...")
        res = run_collinearity_and_shap_for_target(tkey, sdf, tcol, packed, cfg, work_dir, tau_f)
        out["targets"][tkey] = res
        for tier, tv in res["vif_ablation"].items():
            print(f"  {tier:14s}: p={tv['n_features_mean']:4.1f}, maxVIF={tv['max_vif_after_pruning_median']:6.1f} | MAE={tv['mae_rep_mean']:.3f}, R2={tv['r2_rep_mean']:.3f} | SHAP_tau={tv['shap_rank_kendall_tau_mean']:.3f}")

    out["total_elapsed_sec"] = round(time.time() - t0, 1)
    out_path = work_dir / "results" / "09_collinearity_shap.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n=== 09_collinearity_shap COMPLETE in {out['total_elapsed_sec']}s -> {out_path} ===")


if __name__ == "__main__":
    main()
