#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_composite_benchmark.py
Core Stage 1 Common-Population Factorial Design (RQ1, RQ2, RQ3 & Pre-registered Gates E2, E3):
  - Cohort C (Apparent / self-retained subset) + IPW selection-bias-corrected error estimates
  - Cohort A (Common intersection: A_Nstrict & A_H1) -> isolates pure spectral purity effect (Gate E2)
  - Cohort B (Full common population: 100% croplands) -> true operational accuracy comparing
    C0, HF_primary, HF_ndvi_nbr2, HF_moderate_first, BP, QABC (pure reflectance), QABC+Q, HF_primary+Q (Gate E3)
  - Dual targets:
      1. soc_conc (mineral SOC <= 50 g kg^-1, n=7,158)
      2. socs_all (0-20 cm SOC stock, all matched mineral, n=6,128)
      3. socs_meas_bd (0-20 cm SOC stock, directly measured BD ONLY, n=2,189)
  - Stratified Cohort B error breakdown by bare-soil purity tier (truly bare H1/H2 vs moderate H3/H4 vs never-bare C0-only)
  - Spectral-only sensitivity + pre-sampling window sensitivity (utc_date <= survey_date)

ZERO LEAKAGE:
  - Frozen 5x5 100 km spatial splits from 04_splits.py
  - QABC quantile normalizer, tau selection (inner 3-fold spatial CV), LightGBM hyperparameters (inner 3-fold spatial CV),
    and IPW propensity scores are strictly fitted inside each outer training fold.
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
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib
import qabc_engine


LGB_GRID = [
    {"num_leaves": 15, "min_child_samples": 30, "colsample_bytree": 0.8},
    {"num_leaves": 31, "min_child_samples": 25, "colsample_bytree": 0.8},
]


def fit_predict_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    blocks_tr: np.ndarray,
    X_te: np.ndarray,
    n_jobs: int,
    seed: int,
    sample_weight: np.ndarray | None = None,
    tune_inner: bool = True,
) -> tuple[np.ndarray, dict]:
    """Fit LightGBM strictly inside outer training fold (optional fast 3-fold inner spatial CV tuning)."""
    best_params = LGB_GRID[1]
    if tune_inner and len(y_tr) >= 120:
        n_uniq_blk = len(np.unique(blocks_tr))
        n_in = min(3, n_uniq_blk)
        gkf = GroupKFold(n_splits=n_in)
        best_mae = np.inf
        for gp in LGB_GRID:
            maes = []
            for itr, iva in gkf.split(X_tr, y_tr, blocks_tr):
                m = LGBMRegressor(
                    n_estimators=100,
                    learning_rate=0.08,
                    subsample=0.8,
                    subsample_freq=1,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=seed,
                    n_jobs=n_jobs,
                    verbose=-1,
                    **gp,
                )
                sw = sample_weight[itr] if sample_weight is not None else None
                m.fit(X_tr[itr], y_tr[itr], sample_weight=sw)
                maes.append(float(np.mean(np.abs(m.predict(X_tr[iva]) - y_tr[iva]))))
            mean_mae = float(np.mean(maes))
            if mean_mae < best_mae:
                best_mae = mean_mae
                best_params = gp

    final_m = LGBMRegressor(
        n_estimators=220,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
        **best_params,
    )
    final_m.fit(X_tr, y_tr, sample_weight=sample_weight)
    return final_m.predict(X_te), best_params


def build_static_feature_matrix(
    df_sub: pd.DataFrame,
    comp_prefix: str,
    bands: list[str],
    env_cols: list[str],
    include_env: bool = True,
) -> np.ndarray:
    bcols = [f"{comp_prefix}_{b}" for b in bands]
    bmat = df_sub[bcols].to_numpy(dtype=np.float64)
    imat, _ = qabc_engine.derive_spectral_indices_from_bands(bmat)
    if include_env:
        emat = df_sub[env_cols].to_numpy(dtype=np.float64)
        return np.hstack([bmat, imat, emat])
    return np.hstack([bmat, imat])


def evaluate_static_method(
    df_sub: pd.DataFrame,
    y: np.ndarray,
    X: np.ndarray,
    n_repeats: int,
    n_splits: int,
    n_jobs: int,
    seed: int,
    sample_weights_per_rep: np.ndarray | None = None,
    tune_inner: bool = False,
) -> tuple[np.ndarray, dict]:
    """Run 5x5 frozen spatial block CV for a static feature matrix X."""
    n = len(y)
    oof = np.full((n_repeats, n), np.nan, dtype=np.float64)
    rep_metrics = []

    for r in range(n_repeats):
        folds = df_sub[f"rep{r}_fold"].to_numpy()
        blocks = df_sub[f"rep{r}_block"].to_numpy()
        for k in range(n_splits):
            tr = folds != k
            te = folds == k
            if tr.sum() < 20 or te.sum() == 0:
                continue
            sw = sample_weights_per_rep[r, tr] if sample_weights_per_rep is not None else None
            oof[r, te], _ = fit_predict_lgb(
                X[tr], y[tr], blocks[tr], X[te], n_jobs=n_jobs, seed=seed + r * 31 + k,
                sample_weight=sw, tune_inner=tune_inner
            )
        rep_metrics.append(metrics_lib.regression_metrics(y, oof[r]))

    oof_mean = np.nanmean(oof, axis=0)
    summary = summarize_repeats(y, oof, oof_mean, rep_metrics)
    return oof, summary


def evaluate_fold_safe_qabc_and_bp(
    df_sub: pd.DataFrame,
    y: np.ndarray,
    packed: qabc_engine.DailyPacked,
    env_cols: list[str],
    tau_grid: list[float],
    weight_method: str,
    n_repeats: int,
    n_splits: int,
    n_jobs: int,
    seed: int,
    include_env: bool = True,
    hf_prefix: str | None = None,
    bands: list[str] | None = None,
) -> dict[str, tuple[np.ndarray, dict]]:
    """Evaluate BP, QABC (pure reflectance), QABC+Q, and optionally HF+Q strictly inside each outer fold.

    For every outer fold (r, k):
      1. Fit 1st-99th index quantiles strictly on outer training samples.
      2. Fit index weights strictly on outer training samples.
      3. Select optimal tau for QABC and QABC+Q strictly via inner 3-fold spatial CV on training fold!
      4. Fit inner-tuned LightGBM on outer training fold and predict outer test fold.
    """
    n = len(y)
    sids = df_sub["sample_id"].to_numpy()
    sid_idx = np.array([packed.sid_to_idx[s] for s in sids], dtype=np.int32)
    emat = df_sub[env_cols].to_numpy(dtype=np.float64) if include_env else None
    hf_x_base = (
        build_static_feature_matrix(df_sub, hf_prefix, bands, env_cols, include_env=include_env)
        if hf_prefix is not None
        else None
    )

    methods = ["BP", "QABC", "QABC+Q"] + (["HF_primary+Q"] if hf_x_base is not None else [])
    oof_dict = {m: np.full((n_repeats, n), np.nan, dtype=np.float64) for m in methods}
    rep_m_dict = {m: [] for m in methods}
    chosen_taus = {"QABC": [], "QABC+Q": []}

    for r in range(n_repeats):
        folds = df_sub[f"rep{r}_fold"].to_numpy()
        blocks = df_sub[f"rep{r}_block"].to_numpy()

        for k in range(n_splits):
            tr = folds != k
            te = folds == k
            if tr.sum() < 20 or te.sum() == 0:
                continue
            train_sids = set(sids[tr])

            # Step 1 & 2: fit normalizer & weights strictly on outer training samples
            lo, span = qabc_engine.fit_normalizer(packed, train_sids)
            z_all = qabc_engine.transform_indices_01(packed, lo, span)
            rmask_tr = packed.row_mask_for_sids(train_sids)
            weights = qabc_engine.fit_weights(z_all[rmask_tr], method=weight_method)

            # Precompute candidate tau feature matrices for this fold (fast vectorized: ~0.03s each)
            tau_cache = {}
            bp_bands_sub = None
            for ti, tau in enumerate(tau_grid):
                res_q = qabc_engine.compute_qabc_and_bp(packed, z_all, weights, tau=tau, compute_bp=(ti == 0))
                b_sub = res_q["bands"][sid_idx]
                i_sub, _ = qabc_engine.derive_spectral_indices_from_bands(b_sub)
                q_sub = res_q["q_meta"][sid_idx]
                if include_env:
                    x_noq = np.hstack([b_sub, i_sub, emat])
                    x_withq = np.hstack([b_sub, i_sub, emat, q_sub])
                else:
                    x_noq = np.hstack([b_sub, i_sub])
                    x_withq = np.hstack([b_sub, i_sub, q_sub])
                tau_cache[tau] = (x_noq, x_withq, q_sub)
                if ti == 0:
                    bp_bands_sub = res_q["bp_bands"][sid_idx]

            # Method: BP (barest single pixel)
            bp_i, _ = qabc_engine.derive_spectral_indices_from_bands(bp_bands_sub)
            X_bp = np.hstack([bp_bands_sub, bp_i, emat]) if include_env else np.hstack([bp_bands_sub, bp_i])
            oof_dict["BP"][r, te], _ = fit_predict_lgb(
                X_bp[tr], y[tr], blocks[tr], X_bp[te], n_jobs=n_jobs, seed=seed + r * 31 + k, tune_inner=True
            )

            # Inner 3-fold spatial CV for tau selection (fast LGBM during tau search)
            n_in = min(3, len(np.unique(blocks[tr])))
            gkf = GroupKFold(n_splits=n_in)
            inner_splits = list(gkf.split(np.zeros(tr.sum()), y[tr], blocks[tr]))

            for mode_name, slot in [("QABC", 0), ("QABC+Q", 1)]:
                best_tau = tau_grid[2]
                best_in_mae = np.inf
                for tau in tau_grid:
                    X_cand = tau_cache[tau][slot][tr]
                    in_maes = []
                    for itr, iva in inner_splits:
                        m_in = LGBMRegressor(
                            n_estimators=90,
                            learning_rate=0.08,
                            num_leaves=31,
                            min_child_samples=30,
                            subsample=0.8,
                            subsample_freq=1,
                            colsample_bytree=0.8,
                            reg_alpha=0.1,
                            reg_lambda=1.0,
                            random_state=seed + r * 31 + k,
                            n_jobs=n_jobs,
                            verbose=-1,
                        )
                        m_in.fit(X_cand[itr], y[tr][itr])
                        in_maes.append(float(np.mean(np.abs(m_in.predict(X_cand[iva]) - y[tr][iva]))))
                    m_mae = float(np.mean(in_maes))
                    if m_mae < best_in_mae:
                        best_in_mae = m_mae
                        best_tau = tau

                chosen_taus[mode_name].append(float(best_tau))
                X_best = tau_cache[best_tau][slot]
                oof_dict[mode_name][r, te], _ = fit_predict_lgb(
                    X_best[tr], y[tr], blocks[tr], X_best[te], n_jobs=n_jobs, seed=seed + r * 31 + k, tune_inner=True
                )

                # Fair control HF_primary+Q using Q computed at chosen QABC+Q tau
                if mode_name == "QABC+Q" and hf_x_base is not None:
                    q_for_hf = tau_cache[best_tau][2]
                    X_hfq = np.hstack([hf_x_base, q_for_hf])
                    oof_dict["HF_primary+Q"][r, te], _ = fit_predict_lgb(
                        X_hfq[tr], y[tr], blocks[tr], X_hfq[te], n_jobs=n_jobs, seed=seed + r * 31 + k, tune_inner=True
                    )

        for m in methods:
            rep_m_dict[m].append(metrics_lib.regression_metrics(y, oof_dict[m][r]))

    out = {}
    for m in methods:
        oof_mean = np.nanmean(oof_dict[m], axis=0)
        s = summarize_repeats(y, oof_dict[m], oof_mean, rep_m_dict[m])
        if m in chosen_taus:
            s["chosen_taus"] = chosen_taus[m]
            s["median_tau"] = float(np.median(chosen_taus[m]))
        out[m] = (oof_dict[m], s)
    return out


def summarize_repeats(
    y: np.ndarray,
    oof: np.ndarray,
    oof_mean: np.ndarray,
    rep_metrics: list[dict],
) -> dict:
    keys = ["r2", "rmse", "rrmse_pct", "mae", "rpd", "rpiq", "ccc", "bias", "slope", "spearman_rho"]
    summary = {"n": int(len(y)), "n_repeats": int(oof.shape[0])}
    for k in keys:
        vals = [rm[k] for rm in rep_metrics if np.isfinite(rm[k])]
        summary[f"{k}_rep_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
        summary[f"{k}_rep_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
    m_ens = metrics_lib.regression_metrics(y, oof_mean)
    summary["mean_oof_metrics"] = {k: round(float(v), 4) if isinstance(v, float) else v for k, v in m_ens.items()}
    return summary


def ipw_weighted_error(
    y: np.ndarray,
    oof_rep_mean: np.ndarray,
    prop_scores: np.ndarray,
    clip_min: float = 0.05,
) -> dict[str, float]:
    """Estimate target-population MAE/RMSE of a Cohort-C model via stabilized IPW."""
    p = np.clip(prop_scores, clip_min, 1.0)
    w = 1.0 / p
    w = w / np.sum(w)
    err = oof_rep_mean - y
    ipw_mae = float(np.sum(w * np.abs(err)))
    ipw_rmse = float(np.sqrt(np.sum(w * (err ** 2))))
    ipw_bias = float(np.sum(w * err))
    # Weighted R2
    y_bar_w = float(np.sum(w * y))
    var_w = float(np.sum(w * ((y - y_bar_w) ** 2)))
    ipw_r2 = float(1.0 - np.sum(w * (err ** 2)) / var_w) if var_w > 0 else float("nan")
    # Effective sample size (Kish)
    n_eff = float(1.0 / np.sum(w ** 2))
    return {
        "ipw_mae": round(ipw_mae, 4),
        "ipw_rmse": round(ipw_rmse, 4),
        "ipw_r2": round(ipw_r2, 4),
        "ipw_bias": round(ipw_bias, 4),
        "n_raw": int(len(y)),
        "n_eff_kish": round(n_eff, 1),
    }


def run_target_suite(
    target_key: str,
    df_full: pd.DataFrame,
    target_col: str,
    packed: qabc_engine.DailyPacked,
    prop_df: pd.DataFrame,
    cfg: dict,
    work_dir: Path,
    include_env: bool = True,
) -> dict:
    """Run Cohort C (+IPW), Cohort A (A_Nstrict & A_H1), and Cohort B for one target."""
    t_start = time.time()
    bands = cfg["bands"]
    env_cols = cfg["env_covariates"]
    tau_grid = cfg["qabc"]["tau_grid"]
    n_rep = int(cfg["spatial_cv"]["n_repeats"])
    n_spl = int(cfg["spatial_cv"]["n_splits"])
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["models"])
    n_boot = int(cfg["bootstrap"]["n_resamples"])
    boot_seed = int(cfg["seeds"]["bootstrap"])

    df = df_full.merge(prop_df, on="sample_id", how="left").reset_index(drop=True)
    y_all = df[target_col].to_numpy(dtype=np.float64)
    blocks_rep0 = df["rep0_block"].to_numpy()

    out = {
        "target_key": target_key,
        "target_col": target_col,
        "include_env": include_env,
        "n_full": int(len(df)),
        "cohort_C_apparent_and_IPW": {},
        "cohort_A_Nstrict": {},
        "cohort_A_H1": {},
        "cohort_B_full": {},
        "paired_tests": {},
        "stratified_B_by_purity_tier": {},
    }

    # =========================================================================
    # 1. COHORT C (Apparent self-retained subsets) + IPW selection correction
    # =========================================================================
    c_rules = [
        "C0_Clear", "H4_L4_Relaxed", "H3_L3_Moderate", "H2_L2_Strict", "H1_L1_Best",
        "N_relaxed", "N_moderate", "N_strict", "PB_SCMaP",
    ]
    for rule in c_rules:
        mask = df[f"{rule}_nobs"].to_numpy() > 0
        df_r = df.loc[mask].reset_index(drop=True)
        y_r = df_r[target_col].to_numpy(dtype=np.float64)
        X_r = build_static_feature_matrix(df_r, rule, bands, env_cols, include_env=include_env)
        oof_r, summ_r = evaluate_static_method(df_r, y_r, X_r, n_rep, n_spl, n_jobs, seed)

        # Compute IPW-reweighted population error if propensity scores exist for this rule
        p_col_lgb = f"{rule}__prop_lgb_mean"
        if rule == "PB_SCMaP":
            p_col_lgb = "N_moderate__prop_lgb_mean"
        if p_col_lgb in df_r.columns and df_r[p_col_lgb].notna().all():
            oof_mean_r = np.nanmean(oof_r, axis=0)
            summ_r["ipw_reweighted"] = ipw_weighted_error(y_r, oof_mean_r, df_r[p_col_lgb].to_numpy())
            # Also IPW-weighted training (strictly using within-repeat OOF propensity from training folds)
            if rule in ("H1_L1_Best", "H2_L2_Strict", "N_strict"):
                sw_reps = np.zeros((n_rep, len(df_r)), dtype=np.float64)
                for rr in range(n_rep):
                    pr = np.clip(df_r[f"{rule}__prop_lgb_rep{rr}"].to_numpy(), 0.05, 1.0)
                    w = 1.0 / pr
                    sw_reps[rr] = w / np.mean(w)
                oof_ipw_tr, summ_ipw_tr = evaluate_static_method(
                    df_r, y_r, X_r, n_rep, n_spl, n_jobs, seed + 77, sample_weights_per_rep=sw_reps
                )
                summ_r["ipw_trained_reweighted"] = ipw_weighted_error(
                    y_r, np.nanmean(oof_ipw_tr, axis=0), df_r[p_col_lgb].to_numpy()
                )
        out["cohort_C_apparent_and_IPW"][rule] = summ_r
    print(f"  [{target_key}] Cohort C + IPW done ({time.time() - t_start:.1f}s)")

    # =========================================================================
    # 2. COHORT A (Common intersection populations -> pure purity effect, E2)
    # =========================================================================
    for a_name, a_rule, static_list in [
        ("cohort_A_Nstrict", "N_strict", ["C0_Clear", "N_relaxed", "N_moderate", "N_strict", "PB_SCMaP"]),
        ("cohort_A_H1", "H1_L1_Best", ["C0_Clear", "H4_L4_Relaxed", "H3_L3_Moderate", "H2_L2_Strict", "H1_L1_Best"]),
    ]:
        mask_a = df[f"{a_rule}_nobs"].to_numpy() > 0
        df_a = df.loc[mask_a].reset_index(drop=True)
        y_a = df_a[target_col].to_numpy(dtype=np.float64)
        blk_a = df_a["rep0_block"].to_numpy()
        a_oof_means = {}
        a_res = {"n": int(len(df_a)), "descriptive_only_n_lt_300": bool(len(df_a) < 300), "methods": {}}

        for mname in static_list:
            X_a = build_static_feature_matrix(df_a, mname, bands, env_cols, include_env=include_env)
            oof_a, summ_a = evaluate_static_method(df_a, y_a, X_a, n_rep, n_spl, n_jobs, seed, tune_inner=True)
            a_res["methods"][mname] = summ_a
            a_oof_means[mname] = np.nanmean(oof_a, axis=0)

        qabc_a = evaluate_fold_safe_qabc_and_bp(
            df_a, y_a, packed, env_cols, tau_grid, "literature", n_rep, n_spl, n_jobs, seed, include_env=include_env
        )
        for mname, (oof_m, summ_m) in qabc_a.items():
            a_res["methods"][mname] = summ_m
            a_oof_means[mname] = np.nanmean(oof_m, axis=0)

        # Gate E2 paired bootstrap: strictest rule vs C0_Clear (and QABC+Q vs C0_Clear) on identical intersection
        if len(df_a) >= 300:
            a_res["E2_strict_vs_C0_mae"] = metrics_lib.spatial_block_paired_bootstrap(
                y_a, a_oof_means[a_rule], a_oof_means["C0_Clear"], blk_a,
                metric="mae", n_resamples=n_boot, seed=boot_seed
            )
            a_res["E2_strict_vs_C0_rmse"] = metrics_lib.spatial_block_paired_bootstrap(
                y_a, a_oof_means[a_rule], a_oof_means["C0_Clear"], blk_a,
                metric="rmse", n_resamples=n_boot, seed=boot_seed + 1
            )
            a_res["E2_QABC_Q_vs_C0_mae"] = metrics_lib.spatial_block_paired_bootstrap(
                y_a, a_oof_means["QABC+Q"], a_oof_means["C0_Clear"], blk_a,
                metric="mae", n_resamples=n_boot, seed=boot_seed + 2
            )
        out[a_name] = a_res
    print(f"  [{target_key}] Cohort A (Nstrict & H1) done ({time.time() - t_start:.1f}s)")

    # =========================================================================
    # 3. COHORT B (Full common population -> operational mapping, Gate E3)
    # =========================================================================
    b_static_methods = ["C0_Clear", "HF_primary", "HF_ndvi_nbr2", "HF_moderate_first"]
    b_oof_dict = {}
    b_oof_means = {}

    for mname in b_static_methods:
        X_b = build_static_feature_matrix(df, mname, bands, env_cols, include_env=include_env)
        oof_b, summ_b = evaluate_static_method(df, y_all, X_b, n_rep, n_spl, n_jobs, seed, tune_inner=True)
        out["cohort_B_full"][mname] = summ_b
        b_oof_dict[mname] = oof_b
        b_oof_means[mname] = np.nanmean(oof_b, axis=0)

    qabc_b = evaluate_fold_safe_qabc_and_bp(
        df, y_all, packed, env_cols, tau_grid, "literature", n_rep, n_spl, n_jobs, seed,
        include_env=include_env, hf_prefix="HF_primary", bands=bands
    )
    for mname, (oof_m, summ_m) in qabc_b.items():
        out["cohort_B_full"][mname] = summ_m
        b_oof_dict[mname] = oof_m
        b_oof_means[mname] = np.nanmean(oof_m, axis=0)

    # Save Cohort B OOF predictions for downstream plotting & stats
    oof_save = pd.DataFrame({"sample_id": df["sample_id"], target_col: y_all, "rep0_block": blocks_rep0, "HF_primary_tier": df["HF_primary_tier"]})
    for mname, arr in b_oof_means.items():
        oof_save[f"pred_{mname}"] = arr
    suffix = "SpecEnv" if include_env else "SpecOnly"
    oof_save.to_parquet(work_dir / "derived" / f"oof_cohortB_{target_key}_{suffix}.parquet", index=False)

    # Pre-registered Gate E3 & companion paired spatial-block bootstrap comparisons
    pairs = [
        ("E3_QABC_Q_vs_HF_primary", "QABC+Q", "HF_primary"),
        ("QABC_pure_vs_HF_primary", "QABC", "HF_primary"),
        ("QABC_Q_vs_C0_Clear", "QABC+Q", "C0_Clear"),
        ("QABC_Q_vs_HF_ndvi_nbr2", "QABC+Q", "HF_ndvi_nbr2"),
        ("QABC_Q_vs_HF_primary_Q", "QABC+Q", "HF_primary+Q"),
        ("HF_primary_vs_C0_Clear", "HF_primary", "C0_Clear"),
        ("BP_vs_C0_Clear", "BP", "C0_Clear"),
    ]
    for idx_p, (pname, ma, mb) in enumerate(pairs):
        bs_mae = metrics_lib.spatial_block_paired_bootstrap(
            y_all, b_oof_means[ma], b_oof_means[mb], blocks_rep0,
            metric="mae", n_resamples=n_boot, seed=boot_seed + 100 + idx_p
        )
        bs_rmse = metrics_lib.spatial_block_paired_bootstrap(
            y_all, b_oof_means[ma], b_oof_means[mb], blocks_rep0,
            metric="rmse", n_resamples=n_boot, seed=boot_seed + 200 + idx_p
        )
        bs_r2 = metrics_lib.spatial_block_paired_bootstrap(
            y_all, b_oof_means[ma], b_oof_means[mb], blocks_rep0,
            metric="r2", n_resamples=n_boot, seed=boot_seed + 300 + idx_p
        )
        # Also per-repeat consistency count (how many of 5 repeats have delta_mae < 0)
        rep_deltas = [
            float(np.mean(np.abs(b_oof_dict[ma][r] - y_all)) - np.mean(np.abs(b_oof_dict[mb][r] - y_all)))
            for r in range(n_rep)
        ]
        out["paired_tests"][pname] = {
            "mae": bs_mae,
            "rmse": bs_rmse,
            "r2": bs_r2,
            "rep_delta_mae": [round(x, 4) for x in rep_deltas],
            "n_repeats_A_better_mae": int(sum(x < 0 for x in rep_deltas)),
        }

    # Stratified Cohort B error breakdown by pixel bare-soil purity tier (Revision #4 requirement!)
    tier_col = df["HF_primary_tier"].to_numpy()
    tier_groups = {
        "High_Purity_H1_H2": np.isin(tier_col, ["H1_L1_Best", "H2_L2_Strict"]),
        "Moderate_H3_H4": np.isin(tier_col, ["H3_L3_Moderate", "H4_L4_Relaxed"]),
        "Low_Purity_NeverBare_C0only": (tier_col == "C0_Clear"),
    }
    for gname, gmask in tier_groups.items():
        if gmask.sum() < 10:
            continue
        out["stratified_B_by_purity_tier"][gname] = {
            "n": int(gmask.sum()),
            "pct_of_full": round(100.0 * gmask.sum() / len(df), 1),
            "mean_target": round(float(np.mean(y_all[gmask])), 3),
            "methods": {
                mname: {
                    k: round(float(v), 4) if isinstance(v, float) else v
                    for k, v in metrics_lib.regression_metrics(y_all[gmask], b_oof_means[mname][gmask]).items()
                    if k in ("r2", "rmse", "mae", "bias", "ccc")
                }
                for mname in ["C0_Clear", "HF_primary", "HF_ndvi_nbr2", "BP", "QABC", "QABC+Q", "HF_primary+Q"]
            },
        }

    out["elapsed_sec"] = round(time.time() - t_start, 1)
    return out


def run_presampling_sensitivity(
    df_min: pd.DataFrame,
    daily_df: pd.DataFrame,
    cfg: dict,
) -> dict:
    """Quick single-repeat (rep0) pre-sampling window check (utc_date <= survey_date) for SOC conc."""
    bands = cfg["bands"]
    env_cols = cfg["env_covariates"]
    n_spl = int(cfg["spatial_cv"]["n_splits"])
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["models"])

    sub = df_min[df_min["C0_presamp_nobs"] > 0].reset_index(drop=True)
    y = sub["soc_g_kg"].to_numpy(dtype=np.float64)
    blk = sub["rep0_block"].to_numpy()
    daily_pre = daily_df[daily_df["is_presampling"]].copy()
    packed_pre = qabc_engine.DailyPacked(daily_pre)

    res = {"n": int(len(sub)), "methods": {}}
    oofs = {}
    for mname in ["C0_presamp", "HF_presamp"]:
        X = build_static_feature_matrix(sub, mname, bands, env_cols, include_env=True)
        oof, summ = evaluate_static_method(sub, y, X, 1, n_spl, n_jobs, seed)
        res["methods"][mname] = summ["mean_oof_metrics"]
        oofs[mname] = oof[0]

    q_pre = evaluate_fold_safe_qabc_and_bp(
        sub, y, packed_pre, env_cols, cfg["qabc"]["tau_grid"], "literature", 1, n_spl, n_jobs, seed, include_env=True
    )
    for mname, (oof, summ) in q_pre.items():
        res["methods"][f"{mname}_presamp"] = summ["mean_oof_metrics"]
        oofs[f"{mname}_presamp"] = oof[0]

    res["QABC_Q_vs_HF_presamp_mae"] = metrics_lib.spatial_block_paired_bootstrap(
        y, oofs["QABC+Q_presamp"], oofs["HF_presamp"], blk,
        metric="mae", n_resamples=cfg["bootstrap"]["n_resamples"], seed=cfg["seeds"]["bootstrap"] + 999
    )
    return res


def main() -> None:
    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    with open(work_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    targets = pd.read_parquet(work_dir / "derived" / "lucas_targets.parquet")
    comps = pd.read_parquet(work_dir / "derived" / "lucas_composites.parquet")
    splits = pd.read_parquet(work_dir / "splits" / "lucas_spatial_splits.parquet")
    prop_df = pd.read_parquet(work_dir / "derived" / "lucas_oof_propensities.parquet")
    daily_df = pd.read_parquet(Path(cfg["project"]["cache_dir"]) / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)

    df_all = targets.merge(comps, on="sample_id", how="inner").merge(splits, on="sample_id", how="inner")
    df_min = df_all[df_all["is_mineral"]].reset_index(drop=True)
    df_socs_all = df_min[df_min["has_socs_all"]].reset_index(drop=True)
    df_socs_meas = df_min[df_min["has_socs_measured_bd"]].reset_index(drop=True)

    full_results = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "suites": {},
    }

    suite_specs = [
        ("soc_conc_SpecEnv", df_min, "soc_g_kg", True),
        ("socs_all_SpecEnv", df_socs_all, "socs_mg_ha", True),
        ("socs_measBD_SpecEnv", df_socs_meas, "socs_mg_ha", True),
        ("soc_conc_SpecOnly", df_min, "soc_g_kg", False),
        ("socs_measBD_SpecOnly", df_socs_meas, "socs_mg_ha", False),
    ]

    for sname, sdf, tcol, inc_env in suite_specs:
        print(f"\n>>> Running suite: {sname} (n={len(sdf)}, target={tcol}, env={inc_env}) ...")
        sres = run_target_suite(sname, sdf, tcol, packed, prop_df, cfg, work_dir, include_env=inc_env)
        full_results["suites"][sname] = sres
        with open(work_dir / "results" / f"06_suite_{sname}.json", "w", encoding="utf-8") as f:
            json.dump(sres, f, indent=2, ensure_ascii=False)
        b = sres["cohort_B_full"]
        e3 = sres["paired_tests"]["E3_QABC_Q_vs_HF_primary"]["mae"]
        print(
            f"  Done in {sres['elapsed_sec']}s | Cohort B MAE: C0={b['C0_Clear']['mae_rep_mean']:.3f}, "
            f"HF={b['HF_primary']['mae_rep_mean']:.3f}, QABC={b['QABC']['mae_rep_mean']:.3f}, "
            f"QABC+Q={b['QABC+Q']['mae_rep_mean']:.3f} | "
            f"E3 dMAE={e3['delta']:+.4f} [{e3['ci_low']:+.4f}, {e3['ci_high']:+.4f}]"
        )

    print("\n>>> Running pre-sampling sensitivity (utc_date <= survey_date, rep0) ...")
    full_results["presampling_sensitivity"] = run_presampling_sensitivity(df_min, daily_df, cfg)
    full_results["total_elapsed_sec"] = round(time.time() - t0, 1)

    out_path = work_dir / "results" / "06_composite_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print(f"\n=== 06_composite_benchmark COMPLETE in {full_results['total_elapsed_sec']}s -> {out_path} ===")


if __name__ == "__main__":
    main()
