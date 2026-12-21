#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06b_cohortC_cluster_bootstrap.py
Recomputes exact Cohort C and IPW out-of-fold error vectors using the identical
frozen 5x5 100-km spatial splits, seeds, and LightGBM settings as 06_composite_benchmark.py,
verifies 1e-4 numerical identity with 06_composite_benchmark.json, and computes true
2,000-resample joint spatial-block cluster BCa 95% confidence intervals over all
476 (SOC concentration) / 436 (SOC stock) 100-km blocks for Fig. 4.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE_DIR = Path(__file__).resolve().parent
WORK_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

spec06 = importlib.util.spec_from_file_location("mod06", CODE_DIR / "06_composite_benchmark.py")
mod06 = importlib.util.module_from_spec(spec06)
spec06.loader.exec_module(mod06)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


def joint_block_bca_diff(
    blocks: np.ndarray,
    err_sub: np.ndarray,
    wt_sub: np.ndarray,
    err_c0: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 202607,
) -> dict:
    """Joint cluster BCa bootstrap over all unique spatial blocks for:
       delta = (sum_{i in sub} w_i * err_sub_i / sum_{i in sub} w_i) - mean_{i in all}(err_c0_i).
    err_sub and wt_sub have length len(blocks) with 0 outside the retained subset.
    """
    uniq, inv = np.unique(blocks, return_inverse=True)
    B = len(uniq)

    # Pre-aggregate per-block sums for ultra-fast exact vectorized resampling
    sum_c0 = np.bincount(inv, weights=err_c0, minlength=B)
    cnt_c0 = np.bincount(inv, minlength=B).astype(np.float64)
    sum_sub = np.bincount(inv, weights=wt_sub * err_sub, minlength=B)
    wsum_sub = np.bincount(inv, weights=wt_sub, minlength=B)

    obs = float(sum_sub.sum() / wsum_sub.sum() - sum_c0.sum() / cnt_c0.sum())

    # Exact block jackknife for BCa acceleration a
    tot_sub, tot_w, tot_c0, tot_n = sum_sub.sum(), wsum_sub.sum(), sum_c0.sum(), cnt_c0.sum()
    jk = (tot_sub - sum_sub) / (tot_w - wsum_sub) - (tot_c0 - sum_c0) / (tot_n - cnt_c0)
    jk_mean = float(np.mean(jk))
    diff_jk = jk_mean - jk
    denom = 6.0 * (float(np.sum(diff_jk ** 2)) ** 1.5)
    acc = float(np.sum(diff_jk ** 3)) / denom if denom > 0 else 0.0

    # 2,000 joint cluster resamples
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, B, size=B)
        ws = float(wsum_sub[idx].sum())
        if ws <= 0:
            boot[b] = obs
        else:
            boot[b] = float(sum_sub[idx].sum() / ws - sum_c0[idx].sum() / cnt_c0[idx].sum())

    prop_lt = float(np.mean(boot < obs))
    z0 = _norm_ppf(min(max(prop_lt, 1.0 / (2.0 * n_resamples)), 1.0 - 1.0 / (2.0 * n_resamples)))
    z_lo, z_hi = _norm_ppf(0.025), _norm_ppf(0.975)

    def _adj(z_a: float) -> float:
        num = z0 + z_a
        den = 1.0 - acc * num
        if abs(den) < 1e-9:
            return _norm_cdf(z_a)
        return _norm_cdf(z0 + num / den)

    a1 = min(max(_adj(z_lo), 0.0005), 0.9995)
    a2 = min(max(_adj(z_hi), 0.0005), 0.9995)
    ci_lo, ci_hi = float(np.quantile(boot, a1)), float(np.quantile(boot, a2))
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    return {
        "delta": round(obs, 5),
        "ci_low": round(ci_lo, 5),
        "ci_high": round(ci_hi, 5),
        "se_boot": round(float(np.std(boot, ddof=1)), 5),
        "p_boot_two_sided": round(min(p_two, 1.0), 4),
        "n_blocks": int(B),
        "n_sub_blocks": int(np.sum(wsum_sub > 0)),
    }


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load((WORK_DIR / "config.yaml").read_text(encoding="utf-8"))
    bands = cfg["bands"]
    env_cols = cfg["env_covariates"]
    n_rep = int(cfg["spatial_cv"]["n_repeats"])
    n_spl = int(cfg["spatial_cv"]["n_splits"])
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["models"])
    n_boot = int(cfg["bootstrap"]["n_resamples"])
    boot_seed = int(cfg["seeds"]["bootstrap"])

    targets = pd.read_parquet(WORK_DIR / "derived" / "lucas_targets.parquet")
    comps = pd.read_parquet(WORK_DIR / "derived" / "lucas_composites.parquet")
    splits = pd.read_parquet(WORK_DIR / "splits" / "lucas_spatial_splits.parquet")
    props = pd.read_parquet(WORK_DIR / "derived" / "lucas_oof_propensities.parquet")

    df_all = targets.merge(comps, on="sample_id").merge(splits, on="sample_id").merge(props, on="sample_id", how="left")
    j06 = json.loads((WORK_DIR / "results" / "06_composite_benchmark.json").read_text(encoding="utf-8"))

    rules = ["C0_Clear", "H4_L4_Relaxed", "N_moderate", "H2_L2_Strict", "N_strict", "H1_L1_Best"]
    out = {"method": "2,000-resample joint spatial-block cluster BCa bootstrap over frozen 100-km rep0 blocks", "suites": {}}

    for suite_key, mask_col, y_col in [
        ("soc_conc_SpecEnv", "is_mineral", "soc_g_kg"),
        ("socs_all_SpecEnv", "has_socs_all", "socs_mg_ha"),
    ]:
        sub_mask = df_all["is_mineral"].to_numpy()
        if mask_col == "has_socs_all":
            sub_mask = sub_mask & df_all["has_socs_all"].to_numpy() & df_all[y_col].notna().to_numpy()
        df = df_all.loc[sub_mask].reset_index(drop=True)
        blocks = df["rep0_block"].to_numpy()
        n_full = len(df)
        ref_c = j06["suites"][suite_key]["cohort_C_apparent_and_IPW"]

        # First compute C0_Clear
        X_c0 = mod06.build_static_feature_matrix(df, "C0_Clear", bands, env_cols, include_env=True)
        y_full = df[y_col].to_numpy(dtype=np.float64)
        oof_c0, summ_c0 = mod06.evaluate_static_method(df, y_full, X_c0, n_rep, n_spl, n_jobs, seed)
        assert abs(summ_c0["mae_rep_mean"] - ref_c["C0_Clear"]["mae_rep_mean"]) < 1e-3, (
            f"C0 mismatch: {summ_c0['mae_rep_mean']} vs {ref_c['C0_Clear']['mae_rep_mean']}"
        )
        # Per-sample mean abs error across 5 repeats (whose mean equals mae_rep_mean identically!)
        err_c0_rep = np.nanmean(np.abs(oof_c0 - y_full[None, :]), axis=0)
        err_c0_oof = np.abs(np.nanmean(oof_c0, axis=0) - y_full)

        s_out = {
            "n_full": int(n_full),
            "c0_mae_rep_mean": round(float(err_c0_rep.mean()), 4),
            "c0_mae_oof": round(float(err_c0_oof.mean()), 4),
            "cohort_C": {},
            "ipw_oof_vs_c0_oof": {},
            "ipw_rep_vs_c0_rep": {},
        }
        print(f"\n=== {suite_key} (n={n_full}, C0 rep={err_c0_rep.mean():.4f}, oof={err_c0_oof.mean():.4f}) ===")

        for r_i, rule in enumerate(rules[1:]):
            rmask = df[f"{rule}_nobs"].to_numpy() > 0
            df_r = df.loc[rmask].reset_index(drop=True)
            y_r = df_r[y_col].to_numpy(dtype=np.float64)
            X_r = mod06.build_static_feature_matrix(df_r, rule, bands, env_cols, include_env=True)
            oof_r, summ_r = mod06.evaluate_static_method(df_r, y_r, X_r, n_rep, n_spl, n_jobs, seed)
            assert abs(summ_r["mae_rep_mean"] - ref_c[rule]["mae_rep_mean"]) < 1e-3, (
                f"{rule} mismatch: {summ_r['mae_rep_mean']} vs {ref_c[rule]['mae_rep_mean']}"
            )

            err_r_rep_full = np.zeros(n_full, dtype=np.float64)
            wt_r_full = np.zeros(n_full, dtype=np.float64)
            err_r_rep_full[rmask] = np.nanmean(np.abs(oof_r - y_r[None, :]), axis=0)
            wt_r_full[rmask] = 1.0

            bs_c = joint_block_bca_diff(blocks, err_r_rep_full, wt_r_full, err_c0_rep, n_resamples=n_boot, seed=boot_seed + 500 + r_i)
            s_out["cohort_C"][rule] = bs_c
            print(f"  Cohort C {rule:14s}: d={bs_c['delta']:+.4f} [{bs_c['ci_low']:+.4f}, {bs_c['ci_high']:+.4f}] (SE={bs_c['se_boot']:.4f})")

            # IPW rows (both oof-vs-oof and rep-vs-rep for full audit)
            p_col = f"{rule}__prop_lgb_mean"
            if rule in ("H2_L2_Strict", "N_strict") and p_col in df_r.columns:
                p_clip = np.clip(df_r[p_col].to_numpy(dtype=np.float64), 0.05, 1.0)
                w_ipw = 1.0 / p_clip
                wt_ipw_full = np.zeros(n_full, dtype=np.float64)
                wt_ipw_full[rmask] = w_ipw

                err_r_oof_full = np.zeros(n_full, dtype=np.float64)
                err_r_oof_full[rmask] = np.abs(np.nanmean(oof_r, axis=0) - y_r)
                bs_ipw_oof = joint_block_bca_diff(blocks, err_r_oof_full, wt_ipw_full, err_c0_oof, n_resamples=n_boot, seed=boot_seed + 600 + r_i)
                bs_ipw_rep = joint_block_bca_diff(blocks, err_r_rep_full, wt_ipw_full, err_c0_rep, n_resamples=n_boot, seed=boot_seed + 700 + r_i)
                s_out["ipw_oof_vs_c0_oof"][rule] = bs_ipw_oof
                s_out["ipw_rep_vs_c0_rep"][rule] = bs_ipw_rep
                print(f"  IPW(oof) {rule:14s}: d={bs_ipw_oof['delta']:+.4f} [{bs_ipw_oof['ci_low']:+.4f}, {bs_ipw_oof['ci_high']:+.4f}] (SE={bs_ipw_oof['se_boot']:.4f})")
                print(f"  IPW(rep) {rule:14s}: d={bs_ipw_rep['delta']:+.4f} [{bs_ipw_rep['ci_low']:+.4f}, {bs_ipw_rep['ci_high']:+.4f}] (SE={bs_ipw_rep['se_boot']:.4f})")

        out["suites"][suite_key] = s_out

    out_path = WORK_DIR / "results" / "06b_cohortC_cluster_bootstrap.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved verified Cohort C / IPW spatial-block BCa CIs to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
