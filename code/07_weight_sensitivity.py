#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_weight_sensitivity.py (v2 - Stage 2 full parallel Sobol N=256 + PAWN 1000)
Principled weight derivation & Global Sensitivity Analysis (RQ2 & Reviewer 2 #3):
  1. 8-index correlation matrix, VIF, and PCA loadings (on non-water daily LUCAS observations,
     using physically fixed qabc_engine v2 with NDWI water-guard)
  2. Fold-safe comparison of 5 weighting schemes for QABC+Q (Cohort B, 5x5 spatial CV):
     - literature, equal, critic, entropy, pca_pc1
  3. Global Sensitivity Analysis on 8 independent U(0.001, 1.0) latent weights (normalized to sum=1):
     - Variance-based Sobol S1 & ST (Saltelli sampling via SALib.sample.sobol, N=256 full -> 2,560 evals)
     - Distribution/moment-independent PAWN sensitivity indices (SALib.analyze.pawn, 1,000 LHS evals)
     Parallelized cleanly with ProcessPoolExecutor(max_workers=4) x LightGBM(n_jobs=2).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from SALib.analyze import pawn as pawn_analyze
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import latin as latin_sample
from SALib.sample import sobol as sobol_sample
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib
import qabc_engine


# Global worker state for ProcessPoolExecutor (read-only per worker process)
_G = {}


def _init_gsa_worker(
    bands_raw: np.ndarray,
    sample_code: np.ndarray,
    is_water: np.ndarray,
    n_obs: np.ndarray,
    min_ndvi: np.ndarray,
    min_nbr2: np.ndarray,
    max_bsi: np.ndarray,
    sid_idx: np.ndarray,
    emat: np.ndarray,
    y: np.ndarray,
    fold_z: list[np.ndarray],
    fold_masks: list[tuple[np.ndarray, np.ndarray]],
    tau_fixed: float,
    seed: int,
    n_jobs_worker: int,
) -> None:
    _G["bands"] = bands_raw
    _G["codes"] = sample_code
    _G["is_water"] = is_water
    _G["n_obs"] = n_obs
    _G["n_samples_all"] = len(n_obs)
    _G["min_ndvi"] = min_ndvi
    _G["min_nbr2"] = min_nbr2
    _G["max_bsi"] = max_bsi
    _G["sid_idx"] = sid_idx
    _G["emat"] = emat
    _G["y"] = y
    _G["fold_z"] = fold_z
    _G["fold_masks"] = fold_masks
    _G["tau"] = tau_fixed
    _G["seed"] = seed
    _G["n_jobs"] = n_jobs_worker


def _eval_one_weight(u_vec: np.ndarray) -> tuple[float, float]:
    w = u_vec / np.sum(u_vec)
    bands = _G["bands"]
    codes = _G["codes"]
    is_water = _G["is_water"]
    n_obs = _G["n_obs"]
    n_all = _G["n_samples_all"]
    sid_idx = _G["sid_idx"]
    emat = _G["emat"]
    y = _G["y"]
    tau = _G["tau"]
    seed = _G["seed"]
    nj = _G["n_jobs"]

    preds = np.empty(len(y), dtype=np.float64)
    for k, (tr, te) in enumerate(_G["fold_masks"]):
        z_all = _G["fold_z"][k]
        scores = z_all @ w
        if np.any(is_water):
            scores = np.where(is_water, 0.0, scores)

        s_max = np.full(n_all, -np.inf, dtype=np.float64)
        np.maximum.at(s_max, codes, scores)
        s_mean = np.bincount(codes, weights=scores, minlength=n_all) / np.maximum(n_obs, 1.0)
        exp_l = np.exp(np.clip((scores - s_max[codes]) / tau, -500.0, 0.0))
        denom = np.bincount(codes, weights=exp_l, minlength=n_all)
        w_row = exp_l / denom[codes]

        comp_b = np.zeros((n_all, 10), dtype=np.float64)
        for j in range(10):
            comp_b[:, j] = np.bincount(codes, weights=w_row * bands[:, j], minlength=n_all)

        w_lw = np.where(w_row > 1e-15, -w_row * np.log(w_row), 0.0)
        raw_ent = np.bincount(codes, weights=w_lw, minlength=n_all)
        log_n = np.where(n_obs > 1.0, np.log(n_obs), 1.0)
        norm_ent = np.where(n_obs > 1.0, raw_ent / log_n, 0.0)

        b_sub = comp_b[sid_idx]
        i_sub, _ = qabc_engine.derive_spectral_indices_from_bands(b_sub)
        q_sub = np.column_stack([
            n_obs[sid_idx], s_max[sid_idx], s_mean[sid_idx], norm_ent[sid_idx],
            _G["min_ndvi"][sid_idx], _G["min_nbr2"][sid_idx], _G["max_bsi"][sid_idx],
        ])
        X = np.hstack([b_sub, i_sub, emat, q_sub])

        m = LGBMRegressor(
            n_estimators=70,
            learning_rate=0.09,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed + k,
            n_jobs=nj,
            verbose=-1,
        )
        m.fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])

    mae = float(np.mean(np.abs(preds - y)))
    ss_res = float(np.sum((preds - y) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return mae, float(1.0 - ss_res / ss_tot)


def index_collinearity_and_pca(daily_df: pd.DataFrame, min_sids: set[str]) -> dict:
    sub = daily_df[daily_df["sample_id"].isin(min_sids)]
    idx_names = qabc_engine.INDEX_NAMES
    X = sub[idx_names].to_numpy(dtype=np.float64)
    non_water = X[:, qabc_engine.NDWI_COL_IDX] < qabc_engine.NDWI_WATER_GUARD
    Xo = X[non_water] * qabc_engine.BARE_SIGN[None, :]
    corr = pd.DataFrame(np.corrcoef(Xo, rowvar=False), index=idx_names, columns=idx_names)

    R = np.corrcoef(Xo, rowvar=False)
    try:
        R_inv = np.linalg.inv(R)
        vifs = {name: round(float(R_inv[i, i]), 2) for i, name in enumerate(idx_names)}
    except np.linalg.LinAlgError:
        vifs = {name: float("nan") for name in idx_names}

    eigvals, eigvecs = np.linalg.eigh(R)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    var_exp = eigvals / eigvals.sum()
    pc1 = eigvecs[:, 0]
    if np.sum(pc1) < 0:
        pc1 = -pc1
    pc2 = eigvecs[:, 1]

    return {
        "n_daily_obs_nonwater": int(non_water.sum()),
        "n_water_guarded_excluded": int((~non_water).sum()),
        "oriented_corr_matrix": corr.round(4).to_dict(),
        "vif": vifs,
        "pca_var_explained_pct": [round(float(100.0 * v), 2) for v in var_exp],
        "pca_pc1_loadings": {name: round(float(pc1[i]), 4) for i, name in enumerate(idx_names)},
        "pca_pc2_loadings": {name: round(float(pc2[i]), 4) for i, name in enumerate(idx_names)},
    }


def compare_5_weight_schemes(
    df_sub: pd.DataFrame,
    y: np.ndarray,
    packed: qabc_engine.DailyPacked,
    env_cols: list[str],
    tau_fixed: float,
    n_repeats: int,
    n_splits: int,
    n_jobs: int,
    seed: int,
    n_boot: int,
    boot_seed: int,
) -> dict:
    schemes = ["literature", "equal", "critic", "entropy", "pca_pc1"]
    sids = df_sub["sample_id"].to_numpy()
    sid_idx = np.array([packed.sid_to_idx[s] for s in sids], dtype=np.int32)
    emat = df_sub[env_cols].to_numpy(dtype=np.float64)
    blocks_rep0 = df_sub["rep0_block"].to_numpy()

    oof_map = {sc: np.full((n_repeats, len(y)), np.nan, dtype=np.float64) for sc in schemes}
    rep_metrics = {sc: [] for sc in schemes}
    learned_weights = {sc: [] for sc in schemes}

    for r in range(n_repeats):
        folds = df_sub[f"rep{r}_fold"].to_numpy()
        for k in range(n_splits):
            tr = folds != k
            te = folds == k
            train_sids = set(sids[tr])
            lo, span = qabc_engine.fit_normalizer(packed, train_sids)
            z_all = qabc_engine.transform_indices_01(packed, lo, span)
            z_tr = z_all[packed.row_mask_for_sids(train_sids) & (~packed.is_water)]

            for sc in schemes:
                w = qabc_engine.fit_weights(z_tr, method=sc)
                learned_weights[sc].append(w)
                res_q = qabc_engine.compute_qabc_and_bp(packed, z_all, w, tau=tau_fixed, compute_bp=False)
                b_sub = res_q["bands"][sid_idx]
                i_sub, _ = qabc_engine.derive_spectral_indices_from_bands(b_sub)
                q_sub = res_q["q_meta"][sid_idx]
                X = np.hstack([b_sub, i_sub, emat, q_sub])
                m = LGBMRegressor(
                    n_estimators=240, learning_rate=0.05, num_leaves=31, min_child_samples=25,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    reg_alpha=0.1, reg_lambda=1.0, random_state=seed + r * 31 + k, n_jobs=n_jobs, verbose=-1
                )
                m.fit(X[tr], y[tr])
                oof_map[sc][r, te] = m.predict(X[te])

        for sc in schemes:
            rep_metrics[sc].append(metrics_lib.regression_metrics(y, oof_map[sc][r]))

    out = {"tau_fixed": float(tau_fixed), "schemes": {}, "paired_vs_literature": {}}
    oof_means = {sc: np.nanmean(oof_map[sc], axis=0) for sc in schemes}

    for sc in schemes:
        w_arr = np.vstack(learned_weights[sc])
        w_mean = w_arr.mean(axis=0)
        w_sd = w_arr.std(axis=0, ddof=1)
        out["schemes"][sc] = {
            "weights_mean": {nm: round(float(w_mean[i]), 4) for i, nm in enumerate(qabc_engine.INDEX_NAMES)},
            "weights_sd": {nm: round(float(w_sd[i]), 5) for i, nm in enumerate(qabc_engine.INDEX_NAMES)},
            "mae_rep_mean": round(float(np.mean([rm["mae"] for rm in rep_metrics[sc]])), 4),
            "mae_rep_sd": round(float(np.std([rm["mae"] for rm in rep_metrics[sc]], ddof=1)), 4),
            "rmse_rep_mean": round(float(np.mean([rm["rmse"] for rm in rep_metrics[sc]])), 4),
            "r2_rep_mean": round(float(np.mean([rm["r2"] for rm in rep_metrics[sc]])), 4),
            "mean_oof_metrics": {
                k: round(float(v), 4) if isinstance(v, float) else v
                for k, v in metrics_lib.regression_metrics(y, oof_means[sc]).items()
                if k in ("r2", "rmse", "mae", "ccc", "bias")
            },
        }
        if sc != "literature":
            out["paired_vs_literature"][sc] = metrics_lib.spatial_block_paired_bootstrap(
                y, oof_means[sc], oof_means["literature"], blocks_rep0,
                metric="mae", n_resamples=n_boot, seed=boot_seed + abs(hash(sc)) % 1000
            )
    return out


def run_sobol_and_pawn_parallel(
    df_sub: pd.DataFrame,
    y: np.ndarray,
    packed: qabc_engine.DailyPacked,
    env_cols: list[str],
    tau_fixed: float,
    sobol_n: int,
    pawn_n: int,
    n_splits: int,
    max_workers: int,
    n_jobs_worker: int,
    seed: int,
    label: str,
) -> dict:
    t0 = time.time()
    sids = df_sub["sample_id"].to_numpy()
    sid_idx = np.array([packed.sid_to_idx[s] for s in sids], dtype=np.int32)
    emat = df_sub[env_cols].to_numpy(dtype=np.float64)
    folds = df_sub["rep0_fold"].to_numpy()

    fold_z = []
    fold_masks = []
    for k in range(n_splits):
        tr = folds != k
        te = folds == k
        train_sids = set(sids[tr])
        lo, span = qabc_engine.fit_normalizer(packed, train_sids)
        fold_z.append(qabc_engine.transform_indices_01(packed, lo, span))
        fold_masks.append((tr, te))

    problem = {
        "num_vars": len(qabc_engine.INDEX_NAMES),
        "names": qabc_engine.INDEX_NAMES,
        "bounds": [[0.001, 1.0]] * len(qabc_engine.INDEX_NAMES),
    }

    X_sobol = sobol_sample.sample(problem, sobol_n, calc_second_order=False, seed=seed)
    X_pawn = latin_sample.sample(problem, pawn_n, seed=seed + 1000)

    init_args = (
        packed.bands, packed.sample_code, packed.is_water, packed.n_obs_per_sample,
        packed.min_ndvi, packed.min_nbr2, packed.max_bsi, sid_idx, emat, y,
        fold_z, fold_masks, tau_fixed, seed, n_jobs_worker,
    )

    print(f"  [{label}] Parallel Sobol N={sobol_n} ({len(X_sobol)} evals) + PAWN ({len(X_pawn)} evals) with {max_workers} workers x {n_jobs_worker} threads...")
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_gsa_worker, initargs=init_args) as ex:
        sobol_res = []
        for idx, res_pair in enumerate(ex.map(_eval_one_weight, X_sobol, chunksize=8), 1):
            sobol_res.append(res_pair)
            if idx % 320 == 0 or idx == len(X_sobol):
                maes_so_far = [r[0] for r in sobol_res]
                print(f"    [{label}] Sobol {idx}/{len(X_sobol)} ({time.time()-t0:.1f}s) | MAE=[{min(maes_so_far):.4f}, {max(maes_so_far):.4f}]")
        pawn_res = list(ex.map(_eval_one_weight, X_pawn, chunksize=8))

    Y_mae = np.array([r[0] for r in sobol_res], dtype=np.float64)
    Y_r2 = np.array([r[1] for r in sobol_res], dtype=np.float64)
    Y_pawn_mae = np.array([r[0] for r in pawn_res], dtype=np.float64)

    Si = sobol_analyze.analyze(problem, Y_mae, calc_second_order=False, num_resamples=1000, seed=seed)
    Pi = pawn_analyze.analyze(problem, X_pawn, Y_pawn_mae, S=10, seed=seed)

    # Spearman rank correlation of composite score S_t vs literature score across 250 LHS draws (non-water obs)
    w_lit = qabc_engine.LIT_WEIGHTS
    nw_mask = ~packed.is_water
    z_nw = fold_z[0][nw_mask]
    s_lit = z_nw @ w_lit
    rng_s = np.random.default_rng(seed)
    sub_idx = rng_s.choice(len(s_lit), size=min(20000, len(s_lit)), replace=False)
    s_lit_sub = s_lit[sub_idx]
    z_sub = z_nw[sub_idx]
    rhos = [float(sp_stats.spearmanr(s_lit_sub, z_sub @ (X_pawn[i] / np.sum(X_pawn[i]))).statistic) for i in range(min(250, len(X_pawn)))]

    return {
        "label": label,
        "tau_fixed": float(tau_fixed),
        "sobol_N": int(sobol_n),
        "sobol_total_evals": int(len(X_sobol)),
        "pawn_evals": int(len(X_pawn)),
        "mae_distribution_sobol": {
            "min": round(float(Y_mae.min()), 5),
            "p05": round(float(np.percentile(Y_mae, 5)), 5),
            "median": round(float(np.median(Y_mae)), 5),
            "p95": round(float(np.percentile(Y_mae, 95)), 5),
            "max": round(float(Y_mae.max()), 5),
            "sd": round(float(np.std(Y_mae, ddof=1)), 5),
            "range": round(float(Y_mae.max() - Y_mae.min()), 5),
        },
        "r2_distribution_sobol": {
            "min": round(float(Y_r2.min()), 5),
            "median": round(float(np.median(Y_r2)), 5),
            "max": round(float(Y_r2.max()), 5),
            "sd": round(float(np.std(Y_r2, ddof=1)), 5),
        },
        "score_spearman_vs_literature": {
            "median": round(float(np.median(rhos)), 4),
            "p05": round(float(np.percentile(rhos, 5)), 4),
            "min": round(float(np.min(rhos)), 4),
        },
        "sobol": {
            nm: {
                "S1": round(float(Si["S1"][i]), 4),
                "S1_conf": round(float(Si["S1_conf"][i]), 4),
                "ST": round(float(Si["ST"][i]), 4),
                "ST_conf": round(float(Si["ST_conf"][i]), 4),
            }
            for i, nm in enumerate(qabc_engine.INDEX_NAMES)
        },
        "pawn": {
            nm: {
                "median": round(float(Pi["median"][i]), 4),
                "mean": round(float(Pi["mean"][i]), 4),
                "max": round(float(Pi["maximum"][i]), 4),
                "CV": round(float(Pi["CV"][i]), 4),
            }
            for i, nm in enumerate(qabc_engine.INDEX_NAMES)
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sobol-n", type=int, default=256)
    parser.add_argument("--pawn-n", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--worker-threads", type=int, default=2)
    args = parser.parse_args()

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
    df_meas = df_min[df_min["has_socs_measured_bd"]].reset_index(drop=True)

    env_cols = cfg["env_covariates"]
    n_rep = int(cfg["spatial_cv"]["n_repeats"])
    n_spl = int(cfg["spatial_cv"]["n_splits"])
    n_jobs = int(cfg["compute"]["n_jobs"])
    seed = int(cfg["seeds"]["sobol"])
    n_boot = int(cfg["bootstrap"]["n_resamples"])
    boot_seed = int(cfg["seeds"]["bootstrap"])

    print(">>> 1. Non-water 8-index collinearity, VIF & PCA (qabc_engine v2) ...")
    col_info = index_collinearity_and_pca(daily_df, set(df_min["sample_id"]))
    print("  VIFs:", col_info["vif"])
    print("  PCA var explained (%):", col_info["pca_var_explained_pct"][:4])

    print(f">>> 2. Comparing 5 weight schemes (tau_soc={tau_soc}, tau_socs={tau_socs}) ...")
    w5_soc = compare_5_weight_schemes(df_min, df_min["soc_g_kg"].to_numpy(), packed, env_cols, tau_soc, n_rep, n_spl, n_jobs, seed, n_boot, boot_seed)
    w5_socs = compare_5_weight_schemes(df_socs, df_socs["socs_mg_ha"].to_numpy(), packed, env_cols, tau_socs, n_rep, n_spl, n_jobs, seed + 50, n_boot, boot_seed + 50)
    w5_meas = compare_5_weight_schemes(df_meas, df_meas["socs_mg_ha"].to_numpy(), packed, env_cols, tau_socs, n_rep, n_spl, n_jobs, seed + 100, n_boot, boot_seed + 100)
    for tnm, d5 in [("soc_conc", w5_soc), ("socs_all", w5_socs), ("socs_meas_bd", w5_meas)]:
        print(f"  [{tnm}] " + ", ".join(f"{sc}={d5['schemes'][sc]['mae_rep_mean']:.3f}" for sc in ["literature", "equal", "critic", "entropy", "pca_pc1"]))

    print(">>> 3. Running parallel Sobol + PAWN ...")
    gsa_soc = run_sobol_and_pawn_parallel(df_min, df_min["soc_g_kg"].to_numpy(), packed, env_cols, tau_soc, args.sobol_n, args.pawn_n, n_spl, args.workers, args.worker_threads, seed, "SOC_conc")
    gsa_socs = run_sobol_and_pawn_parallel(df_socs, df_socs["socs_mg_ha"].to_numpy(), packed, env_cols, tau_socs, args.sobol_n, args.pawn_n, n_spl, args.workers, args.worker_threads, seed + 500, "SOC_stock")

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "full" if args.sobol_n >= 128 else "pilot",
        "qabc_engine_version": "v2_ndwi_water_guard_key_mapped",
        "index_collinearity_and_pca": col_info,
        "five_weight_schemes": {"soc_conc": w5_soc, "socs_all": w5_socs, "socs_meas_bd": w5_meas},
        "global_sensitivity": {"soc_conc": gsa_soc, "socs_all": gsa_socs},
        "total_elapsed_sec": round(time.time() - t0, 1),
    }

    suffix = "full" if args.sobol_n >= 128 else "pilot"
    out_path = work_dir / "results" / f"07_weight_sensitivity_{suffix}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n=== 07_weight_sensitivity ({suffix}) COMPLETE in {out['total_elapsed_sec']}s -> {out_path} ===")


if __name__ == "__main__":
    main()
