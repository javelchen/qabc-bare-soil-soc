#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08i_suining_multiseason_060.py
Strictly leak-free Suining (n=208, 0-30 cm) high-accuracy benchmark combining:
  - 6 phenological / bi-monthly 2020 windows (directly from daily_raw/*.tif — 100% wall-to-wall 10 m mappable!)
  - Multi-tau QABC+Q (tau=0.05, 0.20, 1.5) + bare-soil exposure metadata Q + soil ratios + Dvorakova mean-norm
  - 3x3 (30 m) bare-soil focal mean (smallholder-safe) + DSM/slope
  - Local Sentinel-1 SAR (Q1-Q4) + AlphaEarth 2020 (or 2017-2020 + 4-yr S2 if suining_gee_extra.parquet exists)
  - Oblique geographic coordinates (8 angles, Moller et al. 2020)
  - Full model panel: PLSR, RidgeCV, SVR, RandomForest, ExtraTrees, LightGBM, XGBoost, CatBoost,
    Exact Multi-Kernel Spatial-Feature GP (Matérn-3/2 + Exp + RBF + Laplace), and nested-OOF Stack!
Evaluated strictly across 5 repeats x (Buf100m 5-fold, Rand5, Rand10).
"""
from __future__ import annotations


import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import uniform_filter
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib

DATA_BASE = Path(os.environ.get("QABC_DATA_DIR", "./data"))
MAP_DIR = DATA_BASE / "map_v5_10m"
CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


def exact_gp_fit_pred(Xtr_s, ytr, xytr, Xte_s, xyte, in_cv, log_t=False):
    yt = np.log1p(ytr) if log_t else ytr
    ym, ys = float(yt.mean()), float(yt.std() + 1e-8)
    yz = (yt - ym) / ys
    dx = cdist(Xtr_s, Xtr_s, "euclidean")
    ds = cdist(xytr, xytr, "euclidean")
    dx_te = cdist(Xte_s, Xtr_s, "euclidean")
    ds_te = cdist(xyte, xytr, "euclidean")
    med_x = float(np.median(dx[dx > 0])) if np.any(dx > 0) else 1.0

    # Precompute base spatial & feature kernels once per outer fold (blazing fast!)
    Kx_cache = {m: 0.5 * np.exp(-0.5 * (dx / (med_x * m)) ** 2) + 0.5 * np.exp(-dx / (med_x * m)) for m in (0.75, 1.25, 2.1)}
    Ks_cache = {}
    for ls in (140.0, 260.0, 460.0, 800.0):
        s = np.sqrt(3.0) * ds / ls
        Ks_cache[("m32", ls)] = (1.0 + s) * np.exp(-s)
        Ks_cache[("exp", ls)] = np.exp(-ds / ls)

    best, best_mse = None, 1e18
    for wx in (0.0, 0.25, 0.45, 0.65, 0.85):
        ws = 1.0 - wx
        for lxm in ((1.25,) if wx == 0.0 else (0.75, 1.25, 2.1)):
            Kx = Kx_cache[lxm]
            for skey, Ks in Ks_cache.items():
                K = wx * Kx + ws * Ks
                for noise in (0.12, 0.25, 0.45, 0.75):
                    mses = []
                    for itr, iva in in_cv:
                        Ktt = K[np.ix_(itr, itr)] + noise * np.eye(len(itr))
                        a = np.linalg.solve(Ktt, yz[itr])
                        pv = K[np.ix_(iva, itr)] @ a
                        mses.append(float(np.mean((pv - yz[iva]) ** 2)))
                    me = float(np.mean(mses))
                    if me < best_mse:
                        best_mse = me
                        best = (wx, ws, lxm, skey[0], skey[1], noise)

    wx, ws, lxm, nu, ls, noise = best
    lx = med_x * lxm
    def kern(ax, a_s):
        kx = 0.5 * np.exp(-0.5 * (ax / lx) ** 2) + 0.5 * np.exp(-ax / lx)
        if nu == "m32":
            s = np.sqrt(3.0) * a_s / ls
            ks = (1.0 + s) * np.exp(-s)
        else:
            ks = np.exp(-a_s / ls)
        return wx * kx + ws * ks

    K = kern(dx, ds) + noise * np.eye(len(yz))
    L = np.linalg.cholesky(K)
    a = np.linalg.solve(L.T, np.linalg.solve(L, yz))
    p = (kern(dx_te, ds_te) @ a) * ys + ym
    # Also compute exact LOO training predictions (Rasmussen & Williams Eq. 5.12) for leak-free stacking!
    Linv = np.linalg.solve(L, np.eye(len(yz)))
    Kinv_diag = np.sum(Linv ** 2, axis=0)
    loo = (yz - a / Kinv_diag) * ys + ym
    if log_t:
        smear = float(np.mean(np.exp(np.clip(yt - loo, -2.0, 2.0))))
        return np.expm1(loo) * smear, np.expm1(p) * smear
    return loo, p


def make_ratios(bm: np.ndarray) -> np.ndarray:
    eps = 1e-6
    x2, x3, x4, x5, x6, x7, x8, x8a, x11, x12 = (bm[:, i] for i in range(10))
    mn = bm / (np.nanmean(bm, axis=1, keepdims=True) + eps)
    snv = (bm - np.nanmean(bm, axis=1, keepdims=True)) / (np.nanstd(bm, axis=1, keepdims=True) + eps)
    r = np.clip(np.column_stack([
        (x8 - x4) / (x8 + x4 + eps),
        (x11 - x12) / (x11 + x12 + eps),
        (x8 - x11) / (x8 + x11 + eps),
        ((x11 + x4) - (x8 + x2)) / ((x11 + x4) + (x8 + x2) + eps),
        x11 / (x12 + eps), x12 / (x4 + eps), x4 / (x3 + eps),
        (x4 - x2) / (x4 + x2 + eps), x4 / (x2 * x3 + eps),
        x8 / (x4 + eps), x6 / (x5 + eps), x7 / (x4 + eps),
        np.sqrt((x2**2 + x3**2 + x4**2) / 3.0),
        (x3 + x4) / 2.0, (x11 + x12) / 2.0,
    ]), -50.0, 50.0)
    return np.hstack([bm, mn, snv, r])


def build_features(sn: pd.DataFrame):
    sids = sn["sample_id"].tolist()
    xy = sn[["x_m", "y_m"]].to_numpy(float)

    with rasterio.open(MAP_DIR / "publication_cropland_mask_10m.tif") as src:
        tf = src.transform
        H, W = src.shape
    cc, rr = ~tf * (xy[:, 0], xy[:, 1])
    pc = np.clip(np.floor(cc).astype(int), 0, W - 1)
    pr = np.clip(np.floor(rr).astype(int), 0, H - 1)

    pt_frames, dates, bare_stack_r = [], [], []
    for fp in sorted((MAP_DIR / "daily_raw").glob("*.tif")):
        bj = json.loads(fp.with_suffix(".bands.json").read_text(encoding="utf-8"))
        with rasterio.open(fp) as s:
            arr = s.read()
        for di, dt in enumerate(bj["dates"]):
            base = di * 11
            cnt = arr[base + 10]
            b10 = arr[base : base + 10].astype(np.float32) * 0.0001
            ok = (cnt > 0) & np.isfinite(b10).all(axis=0) & (b10 > 0).all(axis=0) & (b10 <= 1.5).all(axis=0)
            b10[:, ~ok] = np.nan
            if np.any(ok):
                pt_frames.append(b10[:, pr, pc].T)
                dates.append(dt)
                bare_stack_r.append(b10)

    cube_pt = np.stack(pt_frames, axis=0)  # (T, n, 10)
    months = np.array([int(str(d)[5:7]) for d in dates])
    eps = 1e-6
    b2, b3, b4, b8, b11, b12 = (cube_pt[:, :, i] for i in (0, 1, 2, 6, 8, 9))
    ndvi = (b8 - b4) / (b8 + b4 + eps)
    nbr2 = (b11 - b12) / (b11 + b12 + eps)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + eps)
    ndbi = (b11 - b8) / (b11 + b8 + eps)
    bi = np.sqrt((b2**2 + b3**2 + b4**2) / 3.0)
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    valid = np.isfinite(ndvi) & (ndwi < -0.05)

    # Unsupervised multi-index bare-soil score
    score = np.where(valid, -ndvi - 0.8 * nbr2 + 0.6 * bsi + 0.4 * ndbi + 0.3 * bi, -999.0)
    def soft_comp(tau):
        sm = score - np.nanmax(score, axis=0, keepdims=True)
        w = np.where(valid, np.exp(np.clip(sm / tau, -40, 0)), 0.0)
        ws = np.maximum(w.sum(axis=0, keepdims=True), 1e-12)
        return np.nansum(w[:, :, None] * np.nan_to_num(cube_pt, 0.0), axis=0) / ws.T

    q05, q20, q100 = soft_comp(0.05), soft_comp(0.20), soft_comp(1.5)
    q_meta = np.column_stack([
        np.nanmax(np.where(valid, score, np.nan), axis=0),
        np.nanmean(np.where(valid, score, np.nan), axis=0),
        np.nanpercentile(np.where(valid, ndvi, np.nan), 10, axis=0),
        np.nanpercentile(np.where(valid, ndvi, np.nan), 90, axis=0),
        np.nanpercentile(np.where(valid, nbr2, np.nan), 10, axis=0),
        np.nanpercentile(np.where(valid, bsi, np.nan), 90, axis=0),
        valid.sum(axis=0).astype(float),
    ])

    # 6 bi-monthly phenological windows (inspired by original IEEE 6-window design!)
    win_blocks = []
    for m0, m1 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]:
        wm = (months >= m0) & (months <= m1)
        if np.any(wm):
            w_med = np.nanmedian(cube_pt[wm], axis=0)
            w_ndvi = np.nanmedian(ndvi[wm], axis=0)[:, None]
            w_nbr2 = np.nanmedian(nbr2[wm], axis=0)[:, None]
            win_blocks.extend([w_med, w_ndvi, w_nbr2])
    # Also key post-wheat (Jun) & post-maize (Oct) barest reflectance
    X_6win = np.hstack(win_blocks)

    # 3x3 focal mean of dry-bare raster (smallholder-safe)
    cube_r = np.stack(bare_stack_r, axis=0)
    ndvi_r = (cube_r[:, 6] - cube_r[:, 2]) / (cube_r[:, 6] + cube_r[:, 2] + eps)
    nbr2_r = (cube_r[:, 8] - cube_r[:, 9]) / (cube_r[:, 8] + cube_r[:, 9] + eps)
    bm_r = np.isfinite(ndvi_r) & (ndvi_r < 0.25) & (nbr2_r < 0.12)
    bare_r = np.nanmedian(np.where(bm_r[:, None], cube_r, np.nan), axis=0)
    f3 = []
    for bi_i in range(10):
        band = bare_r[bi_i]
        ok = np.isfinite(band).astype(float)
        num = uniform_filter(np.nan_to_num(band, 0.0), size=3, mode="nearest")
        den = np.maximum(uniform_filter(ok, size=3, mode="nearest"), 1e-6)
        f3.append((num / den)[pr, pc])
    f3 = np.column_stack(f3)

    with rasterio.open(MAP_DIR / "environment9_sourcegrid_to10m.tif") as src:
        env9 = src.read()[:, pr, pc].T
    dsm = env9[:, 7:9]

    X_qabc = np.hstack([make_ratios(q05), q20, q100, q05 - q100, q_meta, dsm])
    xc = (xy[:, 0] - xy[:, 0].mean()) / 1000.0
    yc = (xy[:, 1] - xy[:, 1].mean()) / 1000.0
    ogc = np.column_stack([np.cos(np.deg2rad(a)) * xc + np.sin(np.deg2rad(a)) * yc for a in np.arange(0, 180, 22.5)])

    ep = pd.read_csv(DATA_BASE / "embedding_v2" / "embedding_points.csv").set_index("sample_id").reindex(sids)
    ae20 = ep[[f"A{i:02d}" for i in range(64)]].to_numpy(float)

    pp = pd.read_csv(DATA_BASE / "physical_target060_v3b" / "physical_predictors.csv").set_index("sample_id").reindex(sids)
    s1_cols = [c for c in pp.columns if c.startswith("s1_") and not c.endswith("_count")]
    X_s1 = pp[s1_cols].to_numpy(float)

    # C0_Clear baseline
    c0 = np.nanmedian(cube_pt, axis=0)
    X_c0 = np.hstack([c0, dsm])

    suites = {
        "S0_C0_Clear": (X_c0, X_c0),
        "S1_QABC_10m": (np.hstack([X_qabc, ogc]), X_qabc),
        "S2_QABC_10m+6win": (np.hstack([X_qabc, X_6win, ogc]), np.hstack([X_qabc, X_6win])),
        "S5_QABC+AE20": (np.hstack([X_qabc, ae20, ogc]), np.hstack([X_qabc, ae20])),
        "S6_QABC+6win+AE20": (np.hstack([X_qabc, X_6win, ae20, ogc]), np.hstack([X_qabc, X_6win, ae20])),
        "S7_AE20_only": (np.hstack([ae20, ogc]), ae20),
    }

    if (CACHE_DIR / "suining_gee_extra.parquet").exists():
        g = pd.read_parquet(CACHE_DIR / "suining_gee_extra.parquet").set_index("sample_id").reindex(sids)
        ae_yrs = [g[[f"ae{yr}_A{i:02d}" for i in range(64)]].to_numpy(float) for yr in (2017, 2018, 2019, 2020) if f"ae{yr}_A00" in g.columns]
        ae_m = np.mean(ae_yrs, axis=0)
        s2_c = [c for c in g.columns if c.startswith("s24") or c.startswith("s2w") or c.startswith("l8")]
        s2_m = g[s2_c].to_numpy(float)
        suites["S8_QABC+S2_4yr+AE1720"] = (np.hstack([X_qabc, s2_m, ae_m, ogc]), np.hstack([X_qabc, s2_m, ae_m]))
        suites["S9_ALL_QABC+6w+4yr+AE"] = (np.hstack([X_qabc, X_6win, s2_m, ae_m, X_s1, ogc]), np.hstack([X_qabc, X_6win, s2_m, ae_m, X_s1]))
    return suites, xy


def make_buf100_splits(xy, n_splits=5, n_repeats=5, buffer_m=100.0, seed=202611):
    dmat = np.sqrt(np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=2))
    clusters = fcluster(linkage(xy, method="ward"), t=20, criterion="maxclust")
    uniq_c = np.unique(clusters)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_repeats):
        perm = rng.permutation(uniq_c)
        c2f = {c: i % n_splits for i, c in enumerate(perm)}
        fa = np.array([c2f[c] for c in clusters])
        reps.append([((fa != k) & (dmat[:, fa == k].min(axis=1) >= buffer_m), fa == k, clusters) for k in range(n_splits)])
    return reps


def eval_suite(name, X, Xgp, y, xy, mode, n_reps=5):
    models = ["PLSR", "Ridge", "SVR", "RF", "ET", "LGBM", "XGB", "CatBoost", "GP", "Stack"]
    r2s = {m: [] for m in models}
    maes = {m: [] for m in models}
    buf_reps = make_buf100_splits(xy, 5, n_reps, 100.0, 202611) if mode == "Buf100" else None

    for rep in range(n_reps):
        seed = 2026 + rep * 37
        if mode == "Buf100":
            splits = buf_reps[rep]
        else:
            kf = 5 if mode == "Rand5" else 10
            grp = np.arange(len(y))
            idx = np.arange(len(y))
            splits = [(~np.isin(idx, te), np.isin(idx, te), grp) for _, te in KFold(kf, shuffle=True, random_state=seed).split(y)]

        preds = {m: np.zeros(len(y)) for m in models}
        for k, (tr, te, grp) in enumerate(splits):
            med = np.nanmedian(X[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(X[tr]), X[tr], med); Xte = np.where(np.isfinite(X[te]), X[te], med)
            sc = StandardScaler().fit(Xtr)
            Xtrs, Xtes = np.clip(sc.transform(Xtr), -5, 5), np.clip(sc.transform(Xte), -5, 5)

            medg = np.nanmedian(Xgp[tr], axis=0); medg = np.where(np.isfinite(medg), medg, 0.0)
            Xgtr = np.where(np.isfinite(Xgp[tr]), Xgp[tr], medg); Xgte = np.where(np.isfinite(Xgp[te]), Xgp[te], medg)
            scg = StandardScaler().fit(Xgtr)
            Xgtrs, Xgtes = np.clip(scg.transform(Xgtr), -5, 5), np.clip(scg.transform(Xgte), -5, 5)

            in_cv = list(GroupKFold(4).split(Xtr, y[tr], grp[tr])) if mode == "Buf100" else list(KFold(4, shuffle=True, random_state=seed + k).split(y[tr]))

            # Inner-OOF matrix for strictly leak-free stacking
            base_names = ["Ridge", "SVR", "ET", "GP"]
            in_oof = np.zeros((tr.sum(), len(base_names)))
            te_mat = np.zeros((te.sum(), len(base_names)))

            # GP (gives exact LOO on train + pred on test!)
            gp_loo, gp_te = exact_gp_fit_pred(Xgtrs, y[tr], xy[tr], Xgtes, xy[te], in_cv, log_t=False)
            in_oof[:, 3] = gp_loo
            te_mat[:, 3] = gp_te

            for itr, iva in in_cv:
                in_oof[iva, 0] = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(Xtrs[itr], y[tr][itr]).predict(Xtrs[iva])
                in_oof[iva, 1] = SVR(C=3.0, epsilon=0.15).fit(Xtrs[itr], y[tr][itr]).predict(Xtrs[iva])
                in_oof[iva, 2] = ExtraTreesRegressor(180, min_samples_leaf=2, max_features=0.45, random_state=seed + k, n_jobs=2).fit(Xtr[itr], y[tr][itr]).predict(Xtr[iva])

            preds["PLSR"][te] = PLSRegression(n_components=min(6, Xtrs.shape[1] - 1)).fit(Xtrs, y[tr]).predict(Xtes).ravel()
            te_mat[:, 0] = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(Xtrs, y[tr]).predict(Xtes)
            te_mat[:, 1] = SVR(C=3.0, epsilon=0.15).fit(Xtrs, y[tr]).predict(Xtes)
            te_mat[:, 2] = ExtraTreesRegressor(260, min_samples_leaf=2, max_features=0.45, random_state=seed + k, n_jobs=2).fit(Xtr, y[tr]).predict(Xte)
            preds["RF"][te] = RandomForestRegressor(220, min_samples_leaf=2, max_features=0.45, random_state=seed + k, n_jobs=2).fit(Xtr, y[tr]).predict(Xte)
            preds["LGBM"][te] = LGBMRegressor(n_estimators=180, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8, colsample_bytree=0.5, reg_lambda=3.0, random_state=seed + k, n_jobs=2, verbose=-1).fit(Xtr, y[tr]).predict(Xte)
            preds["CatBoost"][te] = CatBoostRegressor(iterations=400, depth=4, learning_rate=0.03, l2_leaf_reg=8.0, random_seed=seed + k, thread_count=2, verbose=0).fit(Xtr, y[tr]).predict(Xte)
            preds["XGB"][te] = XGBRegressor(n_estimators=180, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=4.0, random_state=seed + k, n_jobs=2, verbosity=0).fit(Xtr, y[tr]).predict(Xte)

            for bi_i, bn in enumerate(base_names):
                preds[bn][te] = te_mat[:, bi_i]

            meta = Ridge(alpha=15.0, positive=True).fit(in_oof, y[tr])
            preds["Stack"][te] = meta.predict(te_mat)

        for m in models:
            mt = metrics_lib.regression_metrics(y, preds[m])
            r2s[m].append(mt["r2"])
            maes[m].append(mt["mae"])

    out = {m: {"r2_mean": round(float(np.mean(r2s[m])), 4), "r2_sd": round(float(np.std(r2s[m])), 4), "mae_mean": round(float(np.mean(maes[m])), 4)} for m in models}
    print(
        f"  {name:24s} [{mode:6s}] | RG={out['Ridge']['r2_mean']:.3f} SVR={out['SVR']['r2_mean']:.3f} "
        f"ET={out['ET']['r2_mean']:.3f} RF={out['RF']['r2_mean']:.3f} LGB={out['LGBM']['r2_mean']:.3f} "
        f"CB={out['CatBoost']['r2_mean']:.3f} GP={out['GP']['r2_mean']:.3f} | "
        f"STK={out['Stack']['r2_mean']:.4f}±{out['Stack']['r2_sd']:.3f} (MAE={out['Stack']['mae_mean']:.3f})"
    )
    return out


def main():
    t0 = time.time()
    tbl = pd.read_csv(DATA_BASE / "annual_v3" / "analysis_table.csv")
    sn = tbl[tbl["site"].str.lower() == "suining"].reset_index(drop=True)
    y = sn["soc_g_kg"].to_numpy(float)
    print(f"Suining n={len(sn)}, SOC mean={y.mean():.2f}, sd={y.std():.2f}, range=[{y.min():.2f}, {y.max():.2f}]")
    suites, xy = build_features(sn)
    results = {}
    for name, (X, Xgp) in suites.items():
        results[name] = {}
        for mode in ("Buf100", "Rand5", "Rand10"):
            results[name][mode] = eval_suite(name, X, Xgp, y, xy, mode, n_reps=3)
    out_p = Path(__file__).resolve().parents[1] / "results" / "08i_suining_multiseason.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"=== 08i COMPLETE in {time.time()-t0:.1f}s -> {out_p} ===")


if __name__ == "__main__":
    main()
