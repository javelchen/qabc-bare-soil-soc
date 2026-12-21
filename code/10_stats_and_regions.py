#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_stats_and_regions.py
Stage 2 Leave-Biogeographic-Region-Out Robustness, Meyer-Pebesma DI/AOA Analysis,
MSE Bias-Variance Decomposition, and Consolidated FDR-Corrected Statistical Inference
(Sections 4.8 & 4.9, Reviewer 1 #4, Reviewer 2 #2, #7, #13):
  1. Leave-Biogeographic-Region-Out CV across Europe's 5 major zones
     (Mediterranean, Atlantic_West, Eastern_Pannonian, Central_Continental, Boreal_Nordic)
     -> Method rank concordance (Kendall's W), MSE Bias^2 share explaining negative R^2 under transfer,
        and Meyer & Pebesma (2021) SHAP-weighted DI & AOA inside-vs-outside error audit.
  2. Consolidated formal statistical table across ALL pre-specified comparisons from 06, 07, 08, 09:
     -> 2,000-resample spatial-block paired BCa 95% CI
     -> Spatial-block paired Wilcoxon signed-rank test
     -> Spatial-block Diebold-Mariano predictive accuracy test
     -> Benjamini-Hochberg FDR-adjusted q-values
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import yaml
from lightgbm import LGBMRegressor
from scipy import stats
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib
import qabc_engine


def kendall_w(rank_matrix: np.ndarray) -> tuple[float, float, float]:
    """Compute Kendall's coefficient of concordance W across m judges (regions) ranking k objects (methods).
    rank_matrix shape = (m_regions, k_methods), lower rank = better.
    Returns (W, chi2, p_value).
    """
    m, k = rank_matrix.shape
    R_j = np.sum(rank_matrix, axis=0)
    R_bar = np.mean(R_j)
    S = float(np.sum((R_j - R_bar) ** 2))
    W = 12.0 * S / (m ** 2 * (k ** 3 - k))
    chi2 = m * (k - 1) * W
    p_val = float(1.0 - stats.chi2.cdf(chi2, df=k - 1))
    return float(W), float(chi2), p_val


def mse_bias_variance_decomp(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    bias = float(np.mean(err))
    bias_sq = bias ** 2
    var_err = float(np.var(err, ddof=0))
    return {
        "mse": round(mse, 4),
        "bias": round(bias, 4),
        "bias_sq": round(bias_sq, 4),
        "bias_sq_pct_of_mse": round(100.0 * bias_sq / max(mse, 1e-12), 1),
        "err_var": round(var_err, 4),
    }


def compute_aoa_di(
    X_train: np.ndarray,
    X_test: np.ndarray,
    weights: np.ndarray,
    train_blocks: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Meyer & Pebesma (2021) Dissimilarity Index (DI) and Area of Applicability (AOA).
    1. Standardize predictors by training mean/SD and multiply by normalized feature weights (SHAP importance).
    2. Compute average pairwise Euclidean distance d_bar of training points (subsampled deterministically if >2,500).
    3. Compute training CV nearest-neighbor distances (excluding same spatial block!) -> threshold = Q3 + 1.5*IQR.
    4. Compute test DI = min_dist(x_test, X_train) / d_bar; AOA = (DI <= threshold).
    """
    mu = np.mean(X_train, axis=0)
    sd = np.std(X_train, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(np.sum(w), 1e-12) * len(w)

    Z_tr = ((X_train - mu) / sd) * w[None, :]
    Z_te = ((X_test - mu) / sd) * w[None, :]

    rng = np.random.default_rng(2026)
    sub_n = min(1500, len(Z_tr))
    sub_idx = rng.choice(len(Z_tr), size=sub_n, replace=False)
    Z_sub = Z_tr[sub_idx]
    # Fast mean pairwise distance via broadcasting chunks
    sum_d, cnt_d = 0.0, 0
    for start in range(0, sub_n, 250):
        diff = Z_sub[start:start + 250, None, :] - Z_sub[None, :, :]
        dmat = np.sqrt(np.sum(diff ** 2, axis=2))
        sum_d += float(np.sum(dmat))
        cnt_d += dmat.size
    d_bar = sum_d / max(cnt_d - sub_n, 1)
    d_bar = max(d_bar, 1e-12)

    # Cross-block nearest-neighbor distance on training set to establish DI threshold
    tr_di = np.empty(len(Z_tr), dtype=np.float64)
    uniq_blk = np.unique(train_blocks)
    # Group blocks into 5 chunks for fast spatial-CV DI threshold estimation
    blk_to_grp = {b: i % 5 for i, b in enumerate(uniq_blk)}
    grp_arr = np.array([blk_to_grp[b] for b in train_blocks])
    for g in range(5):
        val_m = grp_arr == g
        ref_m = ~val_m
        tree = cKDTree(Z_tr[ref_m])
        dists, _ = tree.query(Z_tr[val_m], k=1)
        tr_di[val_m] = dists / d_bar

    q1, q3 = np.percentile(tr_di, [25, 75])
    iqr = q3 - q1
    di_thresh = float(q3 + 1.5 * iqr)

    # Test DI against full training set
    full_tree = cKDTree(Z_tr)
    te_dists, _ = full_tree.query(Z_te, k=1)
    te_di = te_dists / d_bar
    in_aoa = te_di <= di_thresh
    return te_di, di_thresh, in_aoa


def spatial_block_diebold_mariano(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_ids: np.ndarray,
    loss: str = "abs",
) -> dict[str, float]:
    """Spatial-cluster Diebold-Mariano test at the 100 km block level (conservative cluster-robust SE)."""
    la = np.abs(pred_a - y_true) if loss == "abs" else (pred_a - y_true) ** 2
    lb = np.abs(pred_b - y_true) if loss == "abs" else (pred_b - y_true) ** 2
    d_i = la - lb
    uniq, inv = np.unique(block_ids, return_inverse=True)
    # Block-averaged loss differential (weighted by block size via sum_d / mean_n)
    blk_sum = np.bincount(inv, weights=d_i, minlength=len(uniq))
    blk_n = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    blk_mean = blk_sum / blk_n
    m = len(uniq)
    mean_d = float(np.mean(blk_mean))
    se_d = float(np.std(blk_mean, ddof=1) / np.sqrt(m))
    t_stat = mean_d / se_d if se_d > 0 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1))
    return {"dm_t": round(t_stat, 4), "dm_p": p_val, "n_blocks": int(m)}


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    n = len(pvals)
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
        q[i] = min(1.0, prev)
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return [float(x) for x in out]


def run_leave_bioregion_out(
    tkey: str,
    df_sub: pd.DataFrame,
    tcol: str,
    packed: qabc_engine.DailyPacked,
    cfg: dict,
    tau_fixed: float,
) -> dict:
    bands = cfg["bands"]
    env_cols = cfg["env_covariates"]
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["models"])

    df_sub = df_sub.reset_index(drop=True)
    y = df_sub[tcol].to_numpy(dtype=np.float64)
    sids = df_sub["sample_id"].to_numpy()
    sid_idx = np.array([packed.sid_to_idx[s] for s in sids], dtype=np.int32)
    emat = df_sub[env_cols].to_numpy(dtype=np.float64)
    regions = sorted(df_sub["bioregion"].unique())

    methods = ["C0_Clear", "HF_primary", "HF_ndvi_nbr2", "BP", "QABC", "QABC+Q"]
    per_region = {}
    rank_rows = []
    oof_qabc_all = np.full(len(y), np.nan)
    di_qabc_all = np.full(len(y), np.nan)
    aoa_qabc_all = np.zeros(len(y), dtype=bool)
    aoa_thresh_list = []

    for r_idx, reg in enumerate(regions):
        te = (df_sub["bioregion"] == reg).to_numpy()
        tr = ~te
        train_sids = set(sids[tr])
        lo, span = qabc_engine.fit_normalizer(packed, train_sids)
        z_all = qabc_engine.transform_indices_01(packed, lo, span)
        w = qabc_engine.fit_weights(z_all[packed.row_mask_for_sids(train_sids) & (~packed.is_water)], method="literature")
        res_q = qabc_engine.compute_qabc_and_bp(packed, z_all, w, tau=tau_fixed, compute_bp=True)

        b_q = res_q["bands"][sid_idx]
        i_q, _ = qabc_engine.derive_spectral_indices_from_bands(b_q)
        q_meta = res_q["q_meta"][sid_idx]
        b_bp = res_q["bp_bands"][sid_idx]
        i_bp, _ = qabc_engine.derive_spectral_indices_from_bands(b_bp)

        feat_map = {
            "BP": np.hstack([b_bp, i_bp, emat]),
            "QABC": np.hstack([b_q, i_q, emat]),
            "QABC+Q": np.hstack([b_q, i_q, emat, q_meta]),
        }
        for sm in ["C0_Clear", "HF_primary", "HF_ndvi_nbr2"]:
            bm = df_sub[[f"{sm}_{b}" for b in bands]].to_numpy(dtype=np.float64)
            im, _ = qabc_engine.derive_spectral_indices_from_bands(bm)
            feat_map[sm] = np.hstack([bm, im, emat])

        reg_res = {"n_test": int(te.sum()), "mean_y": round(float(y[te].mean()), 3), "methods": {}}
        maes_this_reg = []
        for mname in methods:
            X = feat_map[mname]
            model = LGBMRegressor(
                n_estimators=240, learning_rate=0.05, num_leaves=31, min_child_samples=25,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0, random_state=seed + r_idx, n_jobs=n_jobs, verbose=-1
            )
            model.fit(X[tr], y[tr])
            pred = model.predict(X[te])
            met = metrics_lib.regression_metrics(y[te], pred)
            dec = mse_bias_variance_decomp(y[te], pred)
            reg_res["methods"][mname] = {
                "mae": round(met["mae"], 4),
                "rmse": round(met["rmse"], 4),
                "r2": round(met["r2"], 4),
                "ccc": round(met["ccc"], 4),
                "bias": round(met["bias"], 4),
                "bias_sq_pct_of_mse": dec["bias_sq_pct_of_mse"],
            }
            maes_this_reg.append(met["mae"])

            if mname == "QABC+Q":
                oof_qabc_all[te] = pred
                # SHAP importance strictly on training subsample for Meyer-Pebesma DI weights
                exp = shap.TreeExplainer(model)
                tr_sub = np.linspace(0, tr.sum() - 1, min(1000, tr.sum()), dtype=int)
                sv = np.asarray(exp.shap_values(X[tr][tr_sub]), dtype=np.float64)
                shap_w = np.mean(np.abs(sv), axis=0)
                te_di, di_th, in_aoa = compute_aoa_di(X[tr], X[te], shap_w, df_sub.loc[tr, "rep0_block"].to_numpy())
                di_qabc_all[te] = te_di
                aoa_qabc_all[te] = in_aoa
                aoa_thresh_list.append(di_th)
                reg_res["aoa_QABC_Q"] = {
                    "di_threshold": round(di_th, 4),
                    "pct_in_aoa": round(100.0 * float(in_aoa.mean()), 1),
                    "mae_in_aoa": round(float(np.mean(np.abs(pred[in_aoa] - y[te][in_aoa]))), 4) if in_aoa.sum() >= 5 else None,
                    "mae_out_aoa": round(float(np.mean(np.abs(pred[~in_aoa] - y[te][~in_aoa]))), 4) if (~in_aoa).sum() >= 5 else None,
                    "spearman_DI_abs_err": round(float(stats.spearmanr(te_di, np.abs(pred - y[te])).statistic), 4),
                }

        rank_rows.append(stats.rankdata(maes_this_reg))
        per_region[reg] = reg_res

    rmat = np.vstack(rank_rows)
    W, chi2, p_w = kendall_w(rmat)
    mean_ranks = {m: round(float(rmat[:, j].mean()), 2) for j, m in enumerate(methods)}

    # Overall AOA inside vs outside across all 5 held-out regions
    in_m = aoa_qabc_all
    out_m = ~aoa_qabc_all
    overall_aoa = {
        "n_total": int(len(y)),
        "n_in_aoa": int(in_m.sum()),
        "pct_in_aoa": round(100.0 * float(in_m.mean()), 1),
        "n_out_aoa": int(out_m.sum()),
        "mae_in_aoa": round(float(np.mean(np.abs(oof_qabc_all[in_m] - y[in_m]))), 4) if in_m.sum() >= 5 else None,
        "rmse_in_aoa": round(float(np.sqrt(np.mean((oof_qabc_all[in_m] - y[in_m]) ** 2))), 4) if in_m.sum() >= 5 else None,
        "r2_in_aoa": round(float(metrics_lib.regression_metrics(y[in_m], oof_qabc_all[in_m])["r2"]), 4) if in_m.sum() >= 5 else None,
        "mae_out_aoa": round(float(np.mean(np.abs(oof_qabc_all[out_m] - y[out_m]))), 4) if out_m.sum() >= 5 else None,
        "rmse_out_aoa": round(float(np.sqrt(np.mean((oof_qabc_all[out_m] - y[out_m]) ** 2))), 4) if out_m.sum() >= 5 else None,
        "r2_out_aoa": round(float(metrics_lib.regression_metrics(y[out_m], oof_qabc_all[out_m])["r2"]), 4) if out_m.sum() >= 5 else None,
        "spearman_DI_abs_err_pooled": round(float(stats.spearmanr(di_qabc_all, np.abs(oof_qabc_all - y)).statistic), 4),
    }

    return {
        "target_key": tkey,
        "regions": per_region,
        "rank_stability": {
            "kendall_W": round(W, 4),
            "chi2": round(chi2, 4),
            "p_value": round(p_w, 5),
            "mean_ranks_lower_better": mean_ranks,
        },
        "overall_aoa_audit": overall_aoa,
    }


def build_consolidated_fdr_table(work_dir: Path, cfg: dict) -> list[dict]:
    """Assemble all pre-specified hypothesis comparisons with BCa CI, Wilcoxon, DM test, and BH-FDR q-values."""
    rows = []
    n_boot = int(cfg["bootstrap"]["n_resamples"])
    bseed = int(cfg["seeds"]["bootstrap"])

    # 1. Cohort B compositing comparisons: lock BCa CIs to 06_composite_benchmark.json as single authoritative source
    bp_path = work_dir / "results" / "06_composite_benchmark.json"
    j06_auth = json.loads(bp_path.read_text(encoding="utf-8")) if bp_path.exists() else None
    pt_key_map = {
        "QABC+Q vs HF_primary (E3)": "E3_QABC_Q_vs_HF_primary",
        "QABC_pure vs HF_primary": "QABC_pure_vs_HF_primary",
        "QABC+Q vs C0_Clear": "QABC_Q_vs_C0_Clear",
        "QABC+Q vs HF_ndvi_nbr2": "QABC_Q_vs_HF_ndvi_nbr2",
        "QABC+Q vs HF_primary+Q": "QABC_Q_vs_HF_primary_Q",
    }
    comp_files = [
        ("soc_conc_SpecEnv", "soc_g_kg", "SpecEnv"),
        ("socs_all_SpecEnv", "socs_mg_ha", "SpecEnv"),
        ("socs_measBD_SpecEnv", "socs_mg_ha", "SpecEnv"),
        ("soc_conc_SpecOnly", "soc_g_kg", "SpecOnly"),
        ("socs_measBD_SpecOnly", "socs_mg_ha", "SpecOnly"),
    ]
    for sname, tcol, sfx in comp_files:
        fp = work_dir / "derived" / f"oof_cohortB_{sname}_{sfx}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        y = df[tcol].to_numpy()
        blk = df["rep0_block"].to_numpy()
        auth_pt = (j06_auth["suites"].get(sname, {}).get("paired_tests", {}) if j06_auth else {})
        for cname, ma, mb in [
            ("QABC+Q vs HF_primary (E3)", "pred_QABC+Q", "pred_HF_primary"),
            ("QABC_pure vs HF_primary", "pred_QABC", "pred_HF_primary"),
            ("QABC+Q vs C0_Clear", "pred_QABC+Q", "pred_C0_Clear"),
            ("QABC+Q vs HF_ndvi_nbr2", "pred_QABC+Q", "pred_HF_ndvi_nbr2"),
            ("QABC+Q vs HF_primary+Q", "pred_QABC+Q", "pred_HF_primary+Q"),
        ]:
            pa, pb = df[ma].to_numpy(), df[mb].to_numpy()
            pk = pt_key_map.get(cname)
            if pk and pk in auth_pt and "mae" in auth_pt[pk]:
                bs = auth_pt[pk]["mae"]
            else:
                bs = metrics_lib.spatial_block_paired_bootstrap(y, pa, pb, blk, "mae", n_boot, seed=bseed)
            dm = spatial_block_diebold_mariano(y, pa, pb, blk, loss="abs")
            rows.append({
                "family": "CohortB_Composites",
                "target": sname,
                "comparison": cname,
                "n": int(len(y)),
                "n_blocks": bs["n_blocks"],
                "delta_mae": round(bs["delta"], 4),
                "ci_low": round(bs["ci_low"], 4),
                "ci_high": round(bs["ci_high"], 4),
                "p_boot": bs["p_boot_two_sided"],
                "p_wilcoxon": bs["p_block_wilcoxon"],
                "dm_t": dm["dm_t"],
                "p_dm": dm["dm_p"],
            })

    # 2. Model comparisons from 08_model_benchmark OOF parquets
    for tkey, tcol in [("soc_conc", "soc_g_kg"), ("socs_all", "socs_mg_ha"), ("socs_meas_bd", "socs_mg_ha")]:
        fp = work_dir / "derived" / f"oof_models_{tkey}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        y = df[tcol].to_numpy()
        blk = df["rep0_block"].to_numpy()
        for cname, ma, mb in [
            ("QABC-Stack+RK vs LightGBM", "pred_QABC-Stack+RK", "pred_LightGBM"),
            ("QABC-Stack vs LightGBM", "pred_QABC-Stack", "pred_LightGBM"),
            ("QABC-Stack vs RandomForest", "pred_QABC-Stack", "pred_RandomForest"),
            ("QABC-Stack vs Ridge", "pred_QABC-Stack", "pred_Ridge"),
            ("QABC-Stack vs FLAML (rep0)", "pred_QABC-Stack_rep0", "pred_FLAML_rep0"),
        ]:
            if ma not in df.columns or mb not in df.columns:
                continue
            pa, pb = df[ma].to_numpy(), df[mb].to_numpy()
            bs = metrics_lib.spatial_block_paired_bootstrap(y, pa, pb, blk, "mae", n_boot, seed=bseed + 10)
            dm = spatial_block_diebold_mariano(y, pa, pb, blk, loss="abs")
            rows.append({
                "family": "Model_Benchmark",
                "target": tkey,
                "comparison": cname,
                "n": int(len(y)),
                "n_blocks": bs["n_blocks"],
                "delta_mae": round(bs["delta"], 4),
                "ci_low": round(bs["ci_low"], 4),
                "ci_high": round(bs["ci_high"], 4),
                "p_boot": bs["p_boot_two_sided"],
                "p_wilcoxon": bs["p_block_wilcoxon"],
                "dm_t": dm["dm_t"],
                "p_dm": dm["dm_p"],
            })

    # Apply Benjamini-Hochberg FDR across all comparisons for p_dm and p_wilcoxon
    if rows:
        q_dm = benjamini_hochberg([r["p_dm"] for r in rows])
        q_wilc = benjamini_hochberg([r["p_wilcoxon"] for r in rows])
        for r, qd, qw in zip(rows, q_dm, q_wilc):
            r["q_fdr_dm"] = round(qd, 5)
            r["q_fdr_wilcoxon"] = round(qw, 5)
            r["p_dm"] = round(r["p_dm"], 5)
            r["p_wilcoxon"] = round(r["p_wilcoxon"], 5)
            r["p_boot"] = round(r["p_boot"], 4)
    return rows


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
    comps = pd.read_parquet(work_dir / "derived" / "lucas_composites.parquet")
    splits = pd.read_parquet(work_dir / "splits" / "lucas_spatial_splits.parquet")
    daily_df = pd.read_parquet(Path(cfg["project"]["cache_dir"]) / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)

    df_all = targets.merge(comps, on="sample_id", how="inner").merge(splits, on="sample_id", how="inner")
    df_min = df_all[df_all["is_mineral"]].reset_index(drop=True)
    df_socs = df_min[df_min["has_socs_all"]].reset_index(drop=True)

    print(">>> 1. Leave-Biogeographic-Region-Out CV + AOA/DI audit ...")
    lro_soc = run_leave_bioregion_out("soc_conc", df_min, "soc_g_kg", packed, cfg, tau_soc)
    lro_socs = run_leave_bioregion_out("socs_all", df_socs, "socs_mg_ha", packed, cfg, tau_socs)

    for lbl, r in [("soc_conc", lro_soc), ("socs_all", lro_socs)]:
        rs = r["rank_stability"]
        aoa = r["overall_aoa_audit"]
        print(f"  [{lbl}] Kendall W={rs['kendall_W']:.3f} (p={rs['p_value']:.4f}), mean_ranks={rs['mean_ranks_lower_better']}")
        print(f"  [{lbl}] AOA: in={aoa['pct_in_aoa']}% (MAE={aoa['mae_in_aoa']}), out={100-aoa['pct_in_aoa']:.1f}% (MAE={aoa['mae_out_aoa']}), rho(DI,|err|)={aoa['spearman_DI_abs_err_pooled']}")

    print(">>> 2. Consolidated FDR-corrected statistical table ...")
    fdr_rows = build_consolidated_fdr_table(work_dir, cfg)
    pd.DataFrame(fdr_rows).to_csv(work_dir / "results" / "10_stats_fdr_table.csv", index=False, encoding="utf-8-sig")

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "leave_bioregion_out": {"soc_conc": lro_soc, "socs_all": lro_socs},
        "fdr_statistical_tests": fdr_rows,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = work_dir / "results" / "10_stats_and_regions.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n=== 10_stats_and_regions COMPLETE in {out['total_elapsed_sec']}s -> {out_path} ===")


if __name__ == "__main__":
    main()
