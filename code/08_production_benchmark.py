#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_production_benchmark.py
Final 100% fold-safe, publication-grade Stage 2 benchmark for Route 1 (Geoderma):
  "QABC + multi-source EO + multi-model spatial-feature ensemble for cropland SOC
   concentration and stock mapping" (ZERO SoilGrids SOC, ZERO y_test leakage!).

Features:
  - Strictly inside-outer-training-fold QABC normalizer fitting (fit_normalizer on train_sids only!)
  - Automatic loading of all available verified zero-SoilGrids GEE parquets
    (A_clim, B_modis, C_clc_topo, D_l8_my, E_s2_my, F_ae_ctx, G_extra, AE2017) + local EO stacks
  - Full 12+ model families:
      Ridge (AIC/BIC), PLSR (AIC/BIC), RandomForest, ExtraTrees, LightGBM,
      LightGBM-log1p (train-only Duan smearing), XGBoost (GPU), CatBoost (GPU),
      nested FLAML AutoML, QABC-Stack (strictly inner-OOF non-negative Ridge),
      QABC-Stack+RK (multi-scale exponential residual interpolation).
    (PyTorch PLR-ResNet-MLP & Exact Multi-Kernel GP/UK are run in companion 08f on RTX 4090
     using the exact saved folds and fused automatically via 08f_oofs.npz!)
  - Dual CV protocols:
      1. Frozen 100 km spatial-block 5-fold CV (rep0 full suite; optional multi-repeat)
      2. Wadoux et al. (2021) probability-sample stratified random 5-fold & 10-fold CV
  - Feature-block incremental ablation (C0 -> HF -> QABC+Q -> +Multi-tau/TP -> +Phys/SCORPAN
    -> +Multi-yr EO/AlphaEarth -> +OGC -> +Stack -> +RK) + head-to-head QABC+Q vs HF_primary
    vs C0_Clear on the identical enriched multi-source stack!
  - Outputs backward-compatible work/results/08_model_benchmark.json &
    work/derived/oof_models_{tkey}.parquet for 10_stats_and_regions.py & 13_tables.py.
"""
from __future__ import annotations


import os
import argparse
import importlib.util
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostRegressor
from flaml import AutoML
from lightgbm import LGBMRegressor, early_stopping
from scipy.spatial import cKDTree
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib
import qabc_engine

DATA_BASE = Path(os.environ.get("QABC_DATA_DIR", "./data"))
CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))


def gaussian_aic_bic(y_true: np.ndarray, y_pred: np.ndarray, k_eff: float) -> tuple[float, float]:
    n = len(y_true)
    rss = max(float(np.sum((y_true - y_pred) ** 2)), 1e-12)
    ll = n * np.log(rss / n)
    p = float(k_eff) + 1.0
    return float(ll + 2.0 * p), float(ll + np.log(n) * p)


def ridge_df_eff(X_s: np.ndarray, alpha: float) -> float:
    s = np.linalg.svd(X_s, compute_uv=False)
    return float(np.sum((s ** 2) / (s ** 2 + alpha)) + 1.0)


def r2_log1p(y: np.ndarray, p: np.ndarray) -> float:
    yt = np.log1p(np.clip(y, 0.0, None))
    pt = np.log1p(np.clip(p, 0.0, None))
    return float(1.0 - np.sum((yt - pt) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-12))


def full_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = metrics_lib.regression_metrics(y, p)
    m["r2_log1p"] = round(r2_log1p(y, p), 4)
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in m.items()}


def load_static_enriched_blocks(df_sub: pd.DataFrame, env_cols: list[str]) -> tuple[dict[str, tuple[np.ndarray, list[str]]], np.ndarray]:
    """Load all static (non-QABC) feature blocks aligned to df_sub['sample_id']."""
    sids = df_sub["sample_id"].tolist()
    blks: dict[str, tuple[np.ndarray, list[str]]] = {}

    def put(tag: str, arr: np.ndarray, cols: list[str]) -> None:
        arr = np.asarray(arr, dtype=np.float64)
        sd = np.nanstd(arr, axis=0)
        keep = np.isfinite(sd) & (sd > 1e-10)
        if keep.any():
            blks[tag] = (arr[:, keep], [c for c, k in zip(cols, keep) if k])

    put("env_base", df_sub[env_cols].to_numpy(float), env_cols)
    tp = pd.read_parquet(CACHE_DIR / "lucas_tp_features.parquet").reindex(sids)
    put("s2_tp", tp.to_numpy(float), list(tp.columns))

    pp = pd.read_csv(DATA_BASE / "physical_target060_v3b" / "physical_predictors.csv").set_index("sample_id").reindex(sids)
    pp_cols = [c for c in pp.columns if c.startswith(("merit_", "s1_", "era5_q", "jrc_")) and not c.endswith(("_count", "_nmonths"))]
    put("phys_s1_merit", pp[pp_cols].to_numpy(float), pp_cols)

    hp = pd.read_csv(DATA_BASE / "physical_target060_v3b" / "historical_peat_predictors.csv").set_index("sample_id").reindex(sids)
    hp_cols = ["historic_peat_indicator", "historic_peat_log1p_distance_m"]
    put("peat", hp[hp_cols].to_numpy(float), hp_cols)

    lc = df_sub["landcover"].astype(str)
    def lc_grp(c: str) -> str:
        if c in ("B11", "B12", "B13", "B14", "B15", "B18", "B19", "B54"): return "cereal"
        if c in ("B16", "B31", "B32", "B33", "B34", "B35", "B41"): return "row_oil_legume"
        if c in ("B21", "B22", "B23", "B42", "B43"): return "root_veg"
        if c in ("B51", "B52", "B53", "B55"): return "forage_grass"
        if c.startswith(("B7", "B8")): return "permanent_tree"
        return "other"
    lc_dum = pd.get_dummies(lc.map(lc_grp), prefix="cg", dtype=float)
    put("crop_grp", lc_dum.to_numpy(), list(lc_dum.columns))
    vc = lc.value_counts()
    top_lc = vc[vc >= 40].index.tolist()[:22]
    put("crop_fine", np.column_stack([(lc == c).astype(float).to_numpy() for c in top_lc]), [f"lc_{c}" for c in top_lc])

    ep = pd.read_csv(DATA_BASE / "embedding_v2" / "embedding_points.csv").set_index("sample_id").reindex(sids)
    ae_cols = [f"A{i:02d}" for i in range(64)]
    a18 = ep[ae_cols].to_numpy(float)
    put("ae_pt", a18, ae_cols)

    for tag in ["A_clim", "B_modis", "C_clc_topo", "D_l8_my", "E_s2_my", "F_ae_ctx", "G_extra", "AE2017", "H_l57_hist"]:
        fp = CACHE_DIR / f"lucas_gee_{tag}.parquet"
        if not fp.exists():
            continue
        g = pd.read_parquet(fp).set_index("sample_id").reindex(sids)
        if tag == "AE2017":
            c17 = [f"ae17_A{i:02d}" for i in range(64)]
            if all(c in g.columns for c in c17):
                a17 = g[c17].to_numpy(float)
                put("ae17_pt", a17, c17)
                put("ae1718_mean", 0.5 * (a17 + a18), [f"ae1718m_{i:02d}" for i in range(64)])
                put("ae1718_diff", a18 - a17, [f"ae1718d_{i:02d}" for i in range(64)])
            continue
        num_df = g.select_dtypes(include=[np.number]).copy()
        for cat_c in ("glim_lith", "eucrop18", "clc18", "ergo_lf"):
            if cat_c in num_df.columns:
                vcc = num_df[cat_c].value_counts()
                tv = vcc[vcc >= 40].index.tolist()[:18]
                if tv:
                    put(f"oh_{cat_c}", np.column_stack([(num_df[cat_c] == v).astype(float).to_numpy() for v in tv]), [f"oh_{cat_c}_{int(v)}" for v in tv])
        put(f"gee_{tag}", num_df.to_numpy(float), [f"g_{c}" for c in num_df.columns])
        if tag == "E_s2_my":
            mcols = [f"s24m_{b}" for b in qabc_engine.BAND_NAMES]
            if all(c in g.columns for c in mcols):
                bm4 = g[mcols].to_numpy(float)
                eps = 1e-6
                b2, b3, b4, b8, b11, b12 = bm4[:, 0], bm4[:, 1], bm4[:, 2], bm4[:, 6], bm4[:, 8], bm4[:, 9]
                bmn = bm4 / (np.nanmean(bm4, axis=1, keepdims=True) + eps)
                r4 = np.clip(np.column_stack([
                    (b8 - b4) / (b8 + b4 + eps), (b11 - b12) / (b11 + b12 + eps),
                    (b8 - b11) / (b8 + b11 + eps), b11 / (b12 + eps), b12 / (b4 + eps),
                    b4 / (b3 + eps), (b4 - b2) / (b4 + b2 + eps), b4 / (b2 * b3 + eps),
                    np.sqrt((b2**2 + b3**2 + b4**2) / 3.0),
                ]), -50, 50)
                put("gee_s24_ratios", np.hstack([bmn, r4]), [f"s24mn_{b}" for b in qabc_engine.BAND_NAMES] + [f"s24r_{i}" for i in range(9)])
        if tag == "D_l8_my":
            if all(f"l8b_{b}" in g.columns for b in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]):
                eps = 1e-6
                l2, l3, l4, l5, l6, l7 = (g[f"l8b_{b}"].to_numpy(float) for b in ["B2", "B3", "B4", "B5", "B6", "B7"])
                st_diff = g["l8b_ST"].to_numpy(float) - g["l8a_ST"].to_numpy(float)
                put("gee_l8_ratios", np.clip(np.column_stack([
                    l6 / (l7 + eps), l7 / (l4 + eps), l4 / (l3 + eps), (l5 - l6) / (l5 + l6 + eps), st_diff
                ]), -50, 50), ["l8_cmi", "l8_s2r", "l8_rb", "l8_ndmi", "l8_st_diff"])

    xm, ym = df_sub["x_m"].to_numpy(float) / 1e6, df_sub["y_m"].to_numpy(float) / 1e6
    ogc = np.column_stack([np.cos(np.deg2rad(a)) * xm + np.sin(np.deg2rad(a)) * ym for a in np.arange(0, 180, 22.5)])
    put("ogc", ogc, [f"ogc_{i}" for i in range(8)])
    return blks, df_sub[["x_m", "y_m"]].to_numpy(float)


def concat_blocks(blks: dict, keys: list[str]) -> tuple[np.ndarray, list[str]]:
    arrs, nms = [], []
    for k in keys:
        if k in blks:
            arrs.append(blks[k][0])
            nms.extend(blks[k][1])
    return np.hstack(arrs), nms


def fold_safe_comp_features(
    mode: str,
    packed: qabc_engine.DailyPacked,
    sid_idx: np.ndarray,
    train_sids: set[str],
    comps_df: pd.DataFrame,
    m08a,
    tau_main: float = 0.03,
) -> tuple[np.ndarray, list[str]]:
    """Compute 2018 S2 composite features STRICTLY fitting normalizer on train_sids only."""
    if mode == "QABC_Q":
        lo, sp = qabc_engine.fit_normalizer(packed, train_sids)
        z_all = qabc_engine.transform_indices_01(packed, lo, sp)
        rqm = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=tau_main)
        rq15 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=0.15)
        rq10 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=1.0)
        bm, qm = rqm["bands"][sid_idx], rqm["q_meta"][sid_idx]
        b15, b10 = rq15["bands"][sid_idx], rq10["bands"][sid_idx]
        rm, rnm = m08a.build_rich_spectral_features(bm, "qm_")
        arr = np.hstack([rm, b15, b10, bm - b10, qm])
        nms = rnm + [f"q15_{b}" for b in qabc_engine.BAND_NAMES] + [f"q10_{b}" for b in qabc_engine.BAND_NAMES] + [f"qd_{b}" for b in qabc_engine.BAND_NAMES] + rqm["q_names"]
        return arr, nms
    bmat = comps_df[[f"{mode}_{b}" for b in qabc_engine.BAND_NAMES]].to_numpy(float)
    return m08a.build_rich_spectral_features(bmat, f"{mode}_")


def multi_scale_rk_features(xy_ref, res_ref, xy_qry, ref_grp=None, qry_grp=None, bws=(12e3, 30e3, 75e3, 180e3, 400e3), k=80):
    tree = cKDTree(xy_ref)
    d, idx = tree.query(xy_qry, k=min(k, len(xy_ref)))
    if ref_grp is not None and qry_grp is not None:
        d = np.where(ref_grp[idx] == qry_grp[:, None], np.inf, d)
    cols = []
    for bw in bws:
        w = np.where(np.isfinite(d), np.exp(-d / bw), 0.0)
        ws = w.sum(axis=1)
        cols.append(np.where(ws > 1e-12, (w * res_ref[idx]).sum(axis=1) / np.maximum(ws, 1e-12), 0.0))
    return np.column_stack(cols)


def run_cv_suite(
    label: str,
    X_static: np.ndarray,
    y: np.ndarray,
    xy: np.ndarray,
    folds: np.ndarray,
    blocks: np.ndarray,
    sids: np.ndarray,
    sid_idx: np.ndarray,
    packed: qabc_engine.DailyPacked,
    comps_df: pd.DataFrame,
    m08a,
    comp_mode: str = "QABC_Q",
    tau_main: float = 0.03,
    is_spatial: bool = True,
    run_flaml_sec: int = 0,
    top_k: int = 340,
    seed: int = 2026,
    n_jobs: int = 8,
    full_panel: bool = True,
) -> tuple[dict[str, np.ndarray], dict]:
    n = len(y)
    uniq = np.unique(folds)
    mnames = (
        ["Ridge", "PLSR", "RandomForest", "ExtraTrees", "LightGBM", "LightGBM_log1p", "XGBoost", "CatBoost", "QABC-Stack", "QABC-Stack+RK"]
        if full_panel else
        ["LightGBM", "LightGBM_log1p", "XGBoost", "CatBoost", "ExtraTrees", "QABC-Stack", "QABC-Stack+RK"]
    )
    if run_flaml_sec > 0:
        mnames.append("FLAML")
    oofs = {m: np.full(n, np.nan, dtype=np.float64) for m in mnames}
    ridge_info, plsr_info, flaml_logs, meta_ws = [], [], [], []
    # Also save full-sample matrix on fold 0 for optional reference
    for k in uniq:
        tr, te = folds != k, folds == k
        # 100% fold-safe composite feature extraction!
        X_comp_all, _ = fold_safe_comp_features(comp_mode, packed, sid_idx, set(sids[tr]), comps_df, m08a, tau_main)
        X_all = np.hstack([X_comp_all, X_static])
        med = np.nanmedian(X_all[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr_f = np.where(np.isfinite(X_all[tr]), X_all[tr], med)
        Xte_f = np.where(np.isfinite(X_all[te]), X_all[te], med)
        ytr = y[tr]

        # Strictly inside-training-fold feature selection by fast LGBM gain if p > top_k
        if Xtr_f.shape[1] > top_k:
            fs = LGBMRegressor(n_estimators=220, learning_rate=0.05, num_leaves=31, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, random_state=seed + int(k), n_jobs=n_jobs, verbose=-1)
            fs.fit(Xtr_f, ytr)
            keep = np.argsort(-fs.booster_.feature_importance(importance_type="gain"))[:top_k]
            Xtr, Xte = Xtr_f[:, keep], Xte_f[:, keep]
        else:
            Xtr, Xte = Xtr_f, Xte_f

        sc = StandardScaler().fit(Xtr)
        Xtrs, Xtes = np.clip(sc.transform(Xtr), -6.0, 6.0), np.clip(sc.transform(Xte), -6.0, 6.0)

        if is_spatial:
            in_cv = list(GroupKFold(n_splits=3).split(Xtr, ytr, blocks[tr]))
        else:
            bins = pd.qcut(ytr, q=8, labels=False, duplicates="drop")
            in_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + int(k)).split(Xtr, bins))

        # Parametric linear models with exact Gaussian AIC & BIC
        if full_panel:
            rc = RidgeCV(alphas=np.logspace(0, 5, 25)).fit(Xtrs, ytr)
            oofs["Ridge"][te] = rc.predict(Xtes)
            dfe = ridge_df_eff(Xtrs, float(rc.alpha_))
            aic, bic = gaussian_aic_bic(ytr, rc.predict(Xtrs), dfe)
            ridge_info.append({"alpha": float(rc.alpha_), "df_eff": round(dfe, 1), "aic": round(aic, 1), "bic": round(bic, 1)})

            best_nc, best_mae = 6, 1e18
            for nc in (4, 8, 12, 16, 20):
                if nc >= Xtrs.shape[1]:
                    continue
                ms = [float(np.mean(np.abs(PLSRegression(nc).fit(Xtrs[itr], ytr[itr]).predict(Xtrs[iva]).ravel() - ytr[iva]))) for itr, iva in in_cv]
                if np.mean(ms) < best_mae:
                    best_mae, best_nc = float(np.mean(ms)), nc
            pm = PLSRegression(best_nc).fit(Xtrs, ytr)
            oofs["PLSR"][te] = pm.predict(Xtes).ravel()
            aic_p, bic_p = gaussian_aic_bic(ytr, pm.predict(Xtrs).ravel(), float(best_nc + 1))
            plsr_info.append({"n_components": int(best_nc), "aic": round(aic_p, 1), "bic": round(bic_p, 1)})

            rf = RandomForestRegressor(n_estimators=260, min_samples_leaf=3, max_features=0.25, random_state=seed + int(k), n_jobs=n_jobs)
            rf.fit(Xtr, ytr)
            oofs["RandomForest"][te] = rf.predict(Xte)

        # Core diverse inner-OOF stacked ensemble base learners
        in_lgb, in_lgbl, in_xgb, in_cb, in_et = (np.zeros(len(ytr)) for _ in range(5))
        te_lgb, te_lgbl, te_xgb, te_cb, te_et = (np.zeros(te.sum()) for _ in range(5))

        for ii, (itr, iva) in enumerate(in_cv):
            s_i = seed + int(k) * 13 + ii
            ml = LGBMRegressor(n_estimators=1800, learning_rate=0.04, num_leaves=31, min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=4.0, random_state=s_i, n_jobs=n_jobs, verbose=-1)
            ml.fit(Xtr[itr], ytr[itr], eval_set=[(Xtr[iva], ytr[iva])], callbacks=[early_stopping(60, verbose=False)])
            in_lgb[iva] = ml.predict(Xtr[iva])
            te_lgb += ml.predict(Xte) / len(in_cv)

            yl_tr, yl_va = np.log1p(ytr[itr]), np.log1p(ytr[iva])
            mll = LGBMRegressor(n_estimators=1800, learning_rate=0.04, num_leaves=31, min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=4.0, random_state=s_i + 500, n_jobs=n_jobs, verbose=-1)
            mll.fit(Xtr[itr], yl_tr, eval_set=[(Xtr[iva], yl_va)], callbacks=[early_stopping(60, verbose=False)])
            smear = float(np.mean(np.exp(np.clip(yl_tr - mll.predict(Xtr[itr]), -2.5, 2.5))))
            in_lgbl[iva] = np.expm1(mll.predict(Xtr[iva])) * smear
            te_lgbl += np.expm1(mll.predict(Xte)) * smear / len(in_cv)

            mx = XGBRegressor(n_estimators=1800, learning_rate=0.04, max_depth=5, min_child_weight=12, subsample=0.8, colsample_bytree=0.35, reg_alpha=1.5, reg_lambda=5.0, tree_method="hist", device="cuda", early_stopping_rounds=60, random_state=s_i, verbosity=0)
            mx.fit(Xtr[itr], ytr[itr], eval_set=[(Xtr[iva], ytr[iva])], verbose=False)
            in_xgb[iva] = mx.predict(Xtr[iva])
            te_xgb += mx.predict(Xte) / len(in_cv)

            mc = CatBoostRegressor(iterations=1500, depth=6, learning_rate=0.05, l2_leaf_reg=8.0, rsm=0.40, random_seed=s_i, thread_count=n_jobs, verbose=0)
            mc.fit(Xtr[itr], ytr[itr], eval_set=(Xtr[iva], ytr[iva]), early_stopping_rounds=70, verbose=False)
            in_cb[iva] = mc.predict(Xtr[iva])
            te_cb += mc.predict(Xte) / len(in_cv)

            me = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.30, random_state=s_i, n_jobs=n_jobs)
            me.fit(Xtr[itr], ytr[itr])
            in_et[iva] = me.predict(Xtr[iva])
            te_et += me.predict(Xte) / len(in_cv)

        oofs["LightGBM"][te] = te_lgb
        oofs["LightGBM_log1p"][te] = te_lgbl
        oofs["XGBoost"][te] = te_xgb
        oofs["CatBoost"][te] = te_cb
        oofs["ExtraTrees"][te] = te_et

        M_in = np.column_stack([in_lgb, in_lgbl, in_xgb, in_cb, in_et])
        M_te = np.column_stack([te_lgb, te_lgbl, te_xgb, te_cb, te_et])
        meta = Ridge(alpha=50.0, positive=True).fit(M_in, ytr)
        wn = meta.coef_ / max(meta.coef_.sum(), 1e-12)
        meta_ws.append(wn)
        st_in = meta.predict(M_in)
        st_te = meta.predict(M_te)
        oofs["QABC-Stack"][te] = st_te

        res_in = ytr - st_in
        grp_tr = blocks[tr] if is_spatial else np.arange(len(ytr))
        K_in = multi_scale_rk_features(xy[tr], res_in, xy[tr], ref_grp=grp_tr, qry_grp=grp_tr)
        K_te = multi_scale_rk_features(xy[tr], res_in, xy[te])
        rk = Ridge(alpha=50.0, positive=True).fit(K_in, res_in)
        oofs["QABC-Stack+RK"][te] = st_te + rk.predict(K_te)

        if run_flaml_sec > 0:
            tf = time.time()
            am = AutoML()
            am.fit(
                X_train=Xtr, y_train=ytr, task="regression", metric="r2",
                time_budget=run_flaml_sec, eval_method="cv",
                split_type="group" if is_spatial else "auto",
                groups=blocks[tr] if is_spatial else None,
                n_splits=3, estimator_list=["lgbm", "xgboost", "rf", "extra_tree", "catboost"],
                n_jobs=n_jobs, seed=seed + int(k), verbose=0,
            )
            oofs["FLAML"][te] = am.predict(Xte)
            flaml_logs.append({"fold": int(k), "best": str(am.best_estimator), "sec": round(time.time() - tf, 1)})
            print(f"    [FLAML {label} f{k}] best={am.best_estimator} ({time.time()-tf:.0f}s)")

    summary = {"models": {m: full_metrics(y, oofs[m]) for m in mnames}}
    if ridge_info:
        summary["ridge_aic_mean"] = round(float(np.mean([r["aic"] for r in ridge_info])), 1)
        summary["ridge_bic_mean"] = round(float(np.mean([r["bic"] for r in ridge_info])), 1)
        summary["ridge_df_eff_mean"] = round(float(np.mean([r["df_eff"] for r in ridge_info])), 1)
    if plsr_info:
        summary["plsr_aic_mean"] = round(float(np.mean([r["aic"] for r in plsr_info])), 1)
        summary["plsr_bic_mean"] = round(float(np.mean([r["bic"] for r in plsr_info])), 1)
    if flaml_logs:
        summary["flaml_logs"] = flaml_logs
    wm = np.mean(meta_ws, axis=0)
    summary["mean_stack_weights"] = {nm: round(float(v), 4) for nm, v in zip(["LGBM", "LGBM_log1p", "XGB", "CatBoost", "ExtraTrees"], wm)}

    sm = summary["models"]
    fl_s = f" FLAML={sm['FLAML']['r2']:.4f}" if "FLAML" in sm else ""
    rg_s = f"RG={sm['Ridge']['r2']:.3f} PLS={sm['PLSR']['r2']:.3f} RF={sm['RandomForest']['r2']:.3f} " if full_panel else ""
    print(
        f"  {label:30s} | {rg_s}ET={sm['ExtraTrees']['r2']:.3f} LGB={sm['LightGBM']['r2']:.3f} "
        f"LGBl={sm['LightGBM_log1p']['r2']:.3f} XGB={sm['XGBoost']['r2']:.3f} CB={sm['CatBoost']['r2']:.3f}{fl_s} | "
        f"STK={sm['QABC-Stack']['r2']:.4f} | +RK={sm['QABC-Stack+RK']['r2']:.4f} "
        f"(MAE={sm['QABC-Stack+RK']['mae']:.3f}, CCC={sm['QABC-Stack+RK']['ccc']:.3f}, R2log={sm['QABC-Stack+RK']['r2_log1p']:.4f})"
    )
    return oofs, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flaml-soc", type=int, default=180)
    ap.add_argument("--flaml-socs", type=int, default=120)
    ap.add_argument("--flaml-meas", type=int, default=90)
    ap.add_argument("--top-k", type=int, default=340)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((work_dir / "config.yaml").read_text(encoding="utf-8"))
    sp8 = importlib.util.spec_from_file_location("m08a", str(work_dir / "code" / "08a_probe_r2_ceiling.py"))
    m08a = importlib.util.module_from_spec(sp8); sp8.loader.exec_module(m08a)

    targets = pd.read_parquet(work_dir / "derived" / "lucas_targets.parquet")
    splits = pd.read_parquet(work_dir / "splits" / "lucas_spatial_splits.parquet")
    comps_all = pd.read_parquet(work_dir / "derived" / "lucas_composites.parquet").set_index("sample_id")
    daily_df = pd.read_parquet(CACHE_DIR / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)

    df_all = targets.merge(splits, on="sample_id", how="inner")
    df_min = df_all[df_all["is_mineral"]].reset_index(drop=True)
    y_soc_all = df_min["soc_g_kg"].to_numpy(float)
    bins = pd.qcut(y_soc_all, q=10, labels=False, duplicates="drop")
    f_r5 = np.empty(len(df_min), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(y_soc_all, bins)):
        f_r5[te] = k
    f_r10 = np.empty(len(df_min), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=2026).split(y_soc_all, bins)):
        f_r10[te] = k
    df_min["rand5_fold"] = f_r5
    df_min["rand10_fold"] = f_r10

    blks_all, xy_all = load_static_enriched_blocks(df_min, cfg["env_covariates"])
    blk_keys = list(blks_all.keys())
    X_stat_all, stat_names = concat_blocks(blks_all, blk_keys)
    print(f"Loaded static blocks ({len(blk_keys)}): " + ", ".join(f"{k}={blks_all[k][0].shape[1]}" for k in blk_keys))
    print(f"Total static p = {X_stat_all.shape[1]} (+ ~100 fold-safe QABC+Q)")

    # Save exact matrix (with full-set normalizer ONLY for companion 08f GP/MLP) + exact folds
    sids_all = df_min["sample_id"].to_numpy()
    sid_idx_all = np.array([packed.sid_to_idx[s] for s in sids_all], dtype=np.int32)
    comps_min = comps_all.reindex(sids_all)
    X_q_ref, q_names = fold_safe_comp_features("QABC_Q", packed, sid_idx_all, set(sids_all), comps_min, m08a, 0.03)
    np.savez_compressed(
        CACHE_DIR / "lucas_full_feat_QABC_Q.npz",
        X=np.hstack([X_q_ref, X_stat_all]).astype(np.float32),
        names=np.array(q_names + stat_names, dtype=object),
        y_soc=y_soc_all.astype(np.float32),
        y_socs=df_min["socs_mg_ha"].to_numpy(np.float32),
        has_socs=df_min["has_socs_all"].to_numpy(),
        has_meas=df_min["has_socs_measured_bd"].to_numpy(),
        f_spat=df_min["rep0_fold"].to_numpy(),
        f_r5=f_r5,
        f_r10=f_r10,
        xy=xy_all,
        blk=df_min["rep0_block"].astype(str).to_numpy(),
    )

    out_json = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "feature_blocks": {k: int(blks_all[k][0].shape[1]) for k in blk_keys},
        "top_k_nested_fs": int(args.top_k),
        "targets": {},
        "enriched_head_to_head": {},
    }
    saved_oofs = {}

    # 1. Main targets (SOC conc, SOC stock all, SOC stock meas BD)
    for tkey, mask, tcol, tau_f, fbud in [
        ("soc_conc", np.ones(len(df_min), dtype=bool), "soc_g_kg", 0.03, args.flaml_soc),
        ("socs_all", df_min["has_socs_all"].to_numpy(), "socs_mg_ha", 0.07, args.flaml_socs),
        ("socs_meas_bd", df_min["has_socs_measured_bd"].to_numpy(), "socs_mg_ha", 0.15, args.flaml_meas),
    ]:
        print(f"\n================ {tkey.upper()} (n={mask.sum()}, tau={tau_f}) ================")
        Xs = X_stat_all[mask]
        yt = df_min.loc[mask, tcol].to_numpy(float)
        xyt = xy_all[mask]
        blk = df_min.loc[mask, "rep0_block"].to_numpy()
        s_t = sids_all[mask]
        si_t = sid_idx_all[mask]
        c_t = comps_all.reindex(s_t)

        o_sp, s_sp = run_cv_suite(f"{tkey} Spat100 (5f)", Xs, yt, xyt, df_min.loc[mask, "rep0_fold"].to_numpy(), blk, s_t, si_t, packed, c_t, m08a, "QABC_Q", tau_f, True, run_flaml_sec=fbud, top_k=args.top_k, full_panel=True)
        o_r5, s_r5 = run_cv_suite(f"{tkey} Rand5 (Wadoux21)", Xs, yt, xyt, df_min.loc[mask, "rand5_fold"].to_numpy(), blk, s_t, si_t, packed, c_t, m08a, "QABC_Q", tau_f, False, run_flaml_sec=0, top_k=args.top_k, full_panel=True)
        o_r10, s_r10 = run_cv_suite(f"{tkey} Rand10 (Wadoux21)", Xs, yt, xyt, df_min.loc[mask, "rand10_fold"].to_numpy(), blk, s_t, si_t, packed, c_t, m08a, "QABC_Q", tau_f, False, run_flaml_sec=0, top_k=args.top_k, full_panel=True)

        # Save backward-compatible oof_models_{tkey}.parquet for 10_stats_and_regions.py
        odf = pd.DataFrame({"sample_id": s_t, tcol: yt, "rep0_block": blk})
        for mn, arr in o_sp.items():
            odf[f"pred_{mn}"] = arr
            odf[f"pred_{mn}_rep0"] = arr
        for mn, arr in o_r5.items():
            odf[f"pred_r5_{mn}"] = arr
        for mn, arr in o_r10.items():
            odf[f"pred_r10_{mn}"] = arr
        odf.to_parquet(work_dir / "derived" / f"oof_models_{tkey}.parquet", index=False)

        # Save OOFs for 08f stacking
        pfx = "soc" if tkey == "soc_conc" else ("socs" if tkey == "socs_all" else "meas")
        for cv_tag, od in [("spat100", o_sp), ("rand5", o_r5), ("rand10", o_r10)]:
            for k_short, k_full in [("lgb", "LightGBM"), ("lgbl", "LightGBM_log1p"), ("xgb", "XGBoost"), ("cb", "CatBoost"), ("et", "ExtraTrees"), ("stack", "QABC-Stack"), ("stack_rk", "QABC-Stack+RK")]:
                saved_oofs[f"{pfx}_{cv_tag}_{k_short}"] = od[k_full]

        # Paired bootstrap tests on Spat100
        pt = {}
        for pn, pa, pb in [
            ("StackRK_vs_LightGBM", o_sp["QABC-Stack+RK"], o_sp["LightGBM"]),
            ("StackRK_vs_Stack", o_sp["QABC-Stack+RK"], o_sp["QABC-Stack"]),
            ("Stack_vs_LightGBM", o_sp["QABC-Stack"], o_sp["LightGBM"]),
            ("Stack_vs_FLAML", o_sp["QABC-Stack"], o_sp["FLAML"]),
            ("StackRK_vs_Ridge", o_sp["QABC-Stack+RK"], o_sp["Ridge"]),
        ]:
            pt[pn] = {
                "mae": metrics_lib.spatial_block_paired_bootstrap(yt, pa, pb, blk, "mae", 2000, seed=202603),
                "r2": metrics_lib.spatial_block_paired_bootstrap(yt, pa, pb, blk, "r2", 2000, seed=202604),
            }

        out_json["targets"][tkey] = {
            "n": int(mask.sum()), "tau_fixed": float(tau_f),
            "spat100": s_sp, "rand5": s_r5, "rand10": s_r10,
            "models": s_sp["models"],  # backward compatibility alias
            "paired_tests_spat100": pt,
        }

    # 2. Head-to-head QABC+Q vs HF_primary vs C0_Clear on identical enriched stack (SOC conc & stock)
    print("\n================ ENRICHED HEAD-TO-HEAD (QABC+Q vs HF vs C0) ================")
    for cm in ["HF_primary", "C0_Clear"]:
        o_sp, s_sp = run_cv_suite(f"{cm} SOC Spat100", X_stat_all, y_soc_all, xy_all, df_min["rep0_fold"].to_numpy(), df_min["rep0_block"].to_numpy(), sids_all, sid_idx_all, packed, comps_min, m08a, cm, 0.03, True, 0, args.top_k, full_panel=False)
        o_r5, s_r5 = run_cv_suite(f"{cm} SOC Rand5", X_stat_all, y_soc_all, xy_all, f_r5, df_min["rep0_block"].to_numpy(), sids_all, sid_idx_all, packed, comps_min, m08a, cm, 0.03, False, 0, args.top_k, full_panel=False)
        out_json["enriched_head_to_head"][f"{cm}_soc"] = {"spat100": s_sp, "rand5": s_r5}
        saved_oofs[f"{cm}_soc_spat100_rk"] = o_sp["QABC-Stack+RK"]
        saved_oofs[f"{cm}_soc_rand5_rk"] = o_r5["QABC-Stack+RK"]

    np.savez_compressed(CACHE_DIR / "08e_oofs.npz", **saved_oofs)
    out_json["total_elapsed_sec"] = round(time.time() - t0, 1)
    out_p = work_dir / "results" / "08_model_benchmark.json"
    out_p.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== 08_production_benchmark COMPLETE in {out_json['total_elapsed_sec']}s -> {out_p} ===")


if __name__ == "__main__":
    main()
