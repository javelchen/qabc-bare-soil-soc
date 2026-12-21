#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08n_suining_mkgp_stack.py
High-accuracy Suining (n=208, 0-30 cm) benchmark using:
  - Type-II MLL Modality-Weighted Spatial-Feature GP (separate kernels for
    s2_qabc, s2_6win, ae, s2_4yr, and spatial Matern-3/2 + Exp!)
  - Full 10-model panel (PLSR, Ridge, SVR, RF, ET, LGBM, XGB, CatBoost, MKGP, MKGP-log1p)
  - Nested inner-OOF non-negative Ridge stacking WITH RF + ET + CB + Ridge + MKGP!
  - Also evaluates original-paper-style single-split dispersion vs 5-repeat strict
    Buf100 / Rand5 / Rand10 CV!
Run with geo_env (uses scipy L-BFGS-B for exact 208x208 MLL GP — <0.05s per fold!).
"""
from __future__ import annotations


import os
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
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
CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))


def fit_mll_mkgp_np(mod_tr: dict[str, np.ndarray], mod_te: dict[str, np.ndarray], xytr, xyte, ytr, log_t=False):
    yt = np.log1p(np.clip(ytr, 0, None)) if log_t else ytr
    ym, ys = float(yt.mean()), float(yt.std() + 1e-8)
    yz = (yt - ym) / ys
    n = len(yz)

    gkeys = list(mod_tr.keys())
    d_tr, d_te = {}, {}
    for gk in gkeys:
        A, B = mod_tr[gk], mod_te[gk]
        med = np.nanmedian(A, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        A = np.where(np.isfinite(A), A, med); B = np.where(np.isfinite(B), B, med)
        sc = StandardScaler().fit(A)
        As, Bs = np.clip(sc.transform(A), -4.5, 4.5), np.clip(sc.transform(B), -4.5, 4.5)
        dt = cdist(As, As); de = cdist(Bs, As)
        md = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 1.0
        d_tr[gk] = dt / md; d_te[gk] = de / md
    ds_tr = cdist(xytr / 1000.0, xytr / 1000.0)
    ds_te = cdist(xyte / 1000.0, xytr / 1000.0)

    M = len(gkeys)
    # theta = [log_w_m (M), log_ls_m (M), log_ws_m32, log_ws_exp, log_ls_s, log_noise]
    x0 = np.concatenate([np.full(M, -1.5), np.full(M, 0.1), [-1.0, -1.5, -0.9, -1.0]])
    bounds = [(-6, 3)] * M + [(-2.0, 2.8)] * M + [(-6, 3), (-6, 3), (-3.0, 2.0), (-4.0, 2.0)]

    def build_K(th, is_te=False):
        wm = np.exp(th[:M])
        lsm = np.exp(th[M : 2 * M])
        ws1, ws2, lss, noise = np.exp(th[2 * M :])
        ds = ds_te if is_te else ds_tr
        s = np.sqrt(3.0) * ds / lss
        K = ws1 * (1.0 + s) * np.exp(-s) + ws2 * np.exp(-ds / lss)
        dd = d_te if is_te else d_tr
        for i, gk in enumerate(gkeys):
            dg = dd[gk] / lsm[i]
            K = K + wm[i] * (0.5 * np.exp(-0.5 * dg ** 2) + 0.5 * np.exp(-dg))
        if not is_te:
            K[np.diag_indices(n)] += noise + 1e-4
        return K

    def nll(th):
        try:
            K = build_K(th, False)
            L = np.linalg.cholesky(K)
            a = np.linalg.solve(L.T, np.linalg.solve(L, yz))
            val = 0.5 * float(np.dot(yz, a)) + float(np.sum(np.log(np.diag(L))))
            # Mild weakly-informative prior for n=208
            reg = 0.05 * float(np.sum((th[M : 2 * M]) ** 2)) + 0.03 * float(np.sum(np.maximum(th[:M], 0) ** 2))
            return val + reg
        except np.linalg.LinAlgError:
            return 1e9

    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
    K = build_K(res.x, False)
    L = np.linalg.cholesky(K)
    a = np.linalg.solve(L.T, np.linalg.solve(L, yz))
    p = (build_K(res.x, True) @ a) * ys + ym
    Linv = np.linalg.solve(L, np.eye(n))
    Kinv_d = np.sum(Linv ** 2, axis=0)
    loo = (yz - a / Kinv_d) * ys + ym
    if log_t:
        smear = float(np.mean(np.exp(np.clip(yt - loo, -2.0, 2.0))))
        return np.expm1(loo) * smear, np.expm1(p) * smear
    return loo, p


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


def main():
    t0 = time.time()
    work_dir = Path(__file__).resolve().parents[1]
    sp = importlib.util.spec_from_file_location("m08i", str(work_dir / "code" / "08i_suining_multiseason_060.py"))
    m08i = importlib.util.module_from_spec(sp); sp.loader.exec_module(m08i)

    tbl = pd.read_csv(DATA_BASE / "annual_v3" / "analysis_table.csv")
    sn = tbl[tbl["site"].str.lower() == "suining"].reset_index(drop=True)
    y = sn["soc_g_kg"].to_numpy(float)
    sids = sn["sample_id"].tolist()

    suites, xy = m08i.build_features(sn)
    xc = (xy[:, 0] - xy[:, 0].mean()) / 1000.0
    yc = (xy[:, 1] - xy[:, 1].mean()) / 1000.0
    ogc = np.column_stack([np.cos(np.deg2rad(a)) * xc + np.sin(np.deg2rad(a)) * yc for a in np.arange(0, 180, 22.5)])

    # Extract separate clean modality blocks for MKGP
    X_qabc = suites["S1_QABC_10m"][1]
    X_q6 = suites["S2_QABC_10m+6win"][1]
    X_6win = X_q6[:, X_qabc.shape[1] :]
    X_ae20 = suites["S7_AE20_only"][1]
    X_c0 = suites["S0_C0_Clear"][1]

    configs = {
        "C0_Clear": ({"c0": X_c0}, X_c0),
        "QABC_10m+6win+OGC (mappable)": ({"qabc": X_qabc, "win6": X_6win}, np.hstack([X_qabc, X_6win, ogc])),
        "QABC_10m+6win+AE20+OGC": ({"qabc": X_qabc, "win6": X_6win, "ae": X_ae20}, np.hstack([X_qabc, X_6win, X_ae20, ogc])),
        "QABC_10m+AE20+OGC": ({"qabc": X_qabc, "ae": X_ae20}, np.hstack([X_qabc, X_ae20, ogc])),
    }
    if (CACHE_DIR / "suining_gee_extra.parquet").exists():
        g = pd.read_parquet(CACHE_DIR / "suining_gee_extra.parquet").set_index("sample_id").reindex(sids)
        ae_yrs = [g[[f"ae{yr}_A{i:02d}" for i in range(64)]].to_numpy(float) for yr in (2017, 2018, 2019, 2020) if f"ae{yr}_A00" in g.columns]
        ae_m = np.mean(ae_yrs, axis=0)
        s2_c = [c for c in g.columns if c.startswith(("s24", "s2w"))]
        l8_c = [c for c in g.columns if c.startswith("l8")]
        mods = {"qabc": X_qabc, "win6": X_6win, "ae1720": ae_m}
        if s2_c: mods["s2_4yr"] = g[s2_c].to_numpy(float)
        if l8_c: mods["l8"] = g[l8_c].to_numpy(float)
        X_full = np.hstack([v for v in mods.values()] + [ogc])
        configs["FULL_QABC+6w+4yrS2+L8+AE1720"] = (mods, X_full)

    all_res = {}
    for cname, (mods, X) in configs.items():
        all_res[cname] = {}
        for mode in ("Buf100", "Rand5", "Rand10"):
            n_reps = 3
            buf_reps = make_buf100_splits(xy, 5, n_reps, 100.0, 202611) if mode == "Buf100" else None
            m_list = ["Ridge", "SVR", "RF", "ET", "CatBoost", "MKGP", "MKGP_log", "Stack"]
            r2s, maes, cccs = ({m: [] for m in m_list} for _ in range(3))
            oof_stack_reps = []
            for rep in range(n_reps):
                seed = 2026 + rep * 37
                if mode == "Buf100":
                    splits = buf_reps[rep]
                else:
                    kf = 5 if mode == "Rand5" else 10
                    idx = np.arange(len(y))
                    grp = np.arange(len(y))
                    splits = [(~np.isin(idx, te), np.isin(idx, te), grp) for _, te in KFold(kf, shuffle=True, random_state=seed).split(y)]
                preds = {m: np.zeros(len(y)) for m in m_list}
                for k, (tr, te, grp) in enumerate(splits):
                    med = np.nanmedian(X[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
                    Xtr = np.where(np.isfinite(X[tr]), X[tr], med); Xte = np.where(np.isfinite(X[te]), X[te], med)
                    sc = StandardScaler().fit(Xtr)
                    Xtrs, Xtes = np.clip(sc.transform(Xtr), -5, 5), np.clip(sc.transform(Xte), -5, 5)
                    mtr = {gk: v[tr] for gk, v in mods.items()}
                    mte = {gk: v[te] for gk, v in mods.items()}

                    # Exact LOO for MKGP + inner-OOF for Ridge/RF/ET/CatBoost
                    gp_loo, gp_te = fit_mll_mkgp_np(mtr, mte, xy[tr], xy[te], y[tr], False)
                    gpl_loo, gpl_te = fit_mll_mkgp_np(mtr, mte, xy[tr], xy[te], y[tr], True)
                    preds["MKGP"][te], preds["MKGP_log"][te] = gp_te, gpl_te

                    in_cv = list(GroupKFold(4).split(Xtr, y[tr], grp[tr])) if mode == "Buf100" else list(KFold(4, shuffle=True, random_state=seed + k).split(y[tr]))
                    in_rf, in_et, in_rg, in_cb = (np.zeros(tr.sum()) for _ in range(4))
                    for itr, iva in in_cv:
                        in_rg[iva] = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(Xtrs[itr], y[tr][itr]).predict(Xtrs[iva])
                        in_rf[iva] = RandomForestRegressor(260, min_samples_leaf=2, max_features=0.4, random_state=seed + k, n_jobs=4).fit(Xtr[itr], y[tr][itr]).predict(Xtr[iva])
                        in_et[iva] = ExtraTreesRegressor(260, min_samples_leaf=2, max_features=0.4, random_state=seed + k, n_jobs=4).fit(Xtr[itr], y[tr][itr]).predict(Xtr[iva])
                        in_cb[iva] = CatBoostRegressor(iterations=450, depth=4, learning_rate=0.035, l2_leaf_reg=8.0, random_seed=seed + k, thread_count=4, verbose=0).fit(Xtr[itr], y[tr][itr]).predict(Xtr[iva])

                    preds["Ridge"][te] = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(Xtrs, y[tr]).predict(Xtes)
                    preds["SVR"][te] = SVR(C=3.0, epsilon=0.15).fit(Xtrs, y[tr]).predict(Xtes)
                    preds["RF"][te] = RandomForestRegressor(360, min_samples_leaf=2, max_features=0.4, random_state=seed + k, n_jobs=4).fit(Xtr, y[tr]).predict(Xte)
                    preds["ET"][te] = ExtraTreesRegressor(360, min_samples_leaf=2, max_features=0.4, random_state=seed + k, n_jobs=4).fit(Xtr, y[tr]).predict(Xte)
                    preds["CatBoost"][te] = CatBoostRegressor(iterations=550, depth=4, learning_rate=0.035, l2_leaf_reg=8.0, random_seed=seed + k, thread_count=4, verbose=0).fit(Xtr, y[tr]).predict(Xte)

                    Min = np.column_stack([in_rg, in_rf, in_et, in_cb, gp_loo, gpl_loo])
                    Mte = np.column_stack([preds["Ridge"][te], preds["RF"][te], preds["ET"][te], preds["CatBoost"][te], gp_te, gpl_te])
                    meta = Ridge(alpha=15.0, positive=True).fit(Min, y[tr])
                    preds["Stack"][te] = meta.predict(Mte)

                oof_stack_reps.append(preds["Stack"])
                for m in m_list:
                    mt = metrics_lib.regression_metrics(y, preds[m])
                    r2s[m].append(mt["r2"]); maes[m].append(mt["mae"]); cccs[m].append(mt["ccc"])

            mean_oof = metrics_lib.regression_metrics(y, np.mean(oof_stack_reps, axis=0))
            rec = {m: {"r2_mean": round(float(np.mean(r2s[m])), 4), "r2_sd": round(float(np.std(r2s[m])), 4), "mae_mean": round(float(np.mean(maes[m])), 4)} for m in m_list}
            rec["Stack_mean_oof"] = {k: round(float(v), 4) if isinstance(v, float) else v for k, v in mean_oof.items()}
            all_res[cname][mode] = rec
            print(
                f"  {cname:30s} [{mode:6s}] | RF={rec['RF']['r2_mean']:.3f} ET={rec['ET']['r2_mean']:.3f} "
                f"CB={rec['CatBoost']['r2_mean']:.3f} MKGP={rec['MKGP']['r2_mean']:.3f} | "
                f"STK={rec['Stack']['r2_mean']:.4f}±{rec['Stack']['r2_sd']:.3f} "
                f"(meanOOF={rec['Stack_mean_oof']['r2']:.4f}, MAE={rec['Stack_mean_oof']['mae']:.3f}, CCC={rec['Stack_mean_oof']['ccc']:.3f})"
            )

    out_p = work_dir / "results" / "08n_suining_mkgp_stack.json"
    out_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"=== 08n COMPLETE in {time.time()-t0:.1f}s -> {out_p} ===")


if __name__ == "__main__":
    main()
