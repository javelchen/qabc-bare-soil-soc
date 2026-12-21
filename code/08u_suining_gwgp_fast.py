#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08u_suining_gwgp_fast.py
Fast 30-second test of Fold-Safe Gain-Weighted Spatial-Feature GP + RF + ET + CatBoost
on Suining (n=208, 0-30 cm) for both:
  (A) 100% natively 10 m wall-to-wall mappable QABC_10m + 6win + OGC
  (B) Full multi-year QABC + 6win + 4yrS2 + L8 + AE1720 + OGC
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "code"))
import metrics_lib

DATA_BASE = Path(os.environ.get("QABC_DATA_DIR", "./data"))
CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))


def fit_gwgp_suining(Xtr, ytr, xytr, Xte, xyte, gw, power=0.6):
    ym, ys = float(ytr.mean()), float(ytr.std() + 1e-8)
    yz = (ytr - ym) / ys
    n = len(yz)
    trf = StandardScaler().fit(Xtr)
    As, Bs = np.clip(trf.transform(Xtr), -4.5, 4.5), np.clip(trf.transform(Xte), -4.5, 4.5)
    w = np.power(gw, power)
    w = w / (np.mean(w) + 1e-8)
    As, Bs = As * w[None, :], Bs * w[None, :]
    dx_tr, dx_te = cdist(As, As), cdist(Bs, As)
    mdx = float(np.median(dx_tr[dx_tr > 0])) if np.any(dx_tr > 0) else 1.0
    dx_tr /= mdx; dx_te /= mdx
    ds_tr, ds_te = cdist(xytr / 1000.0, xytr / 1000.0), cdist(xyte / 1000.0, xytr / 1000.0)

    def build_K(th, te=False):
        wf1, wf2, lf, ws1, ws2, ls, noise = np.exp(th)
        dx = dx_te if te else dx_tr
        ds = ds_te if te else ds_tr
        s = np.sqrt(3.0) * ds / ls
        K = wf1 * np.exp(-0.5 * (dx / lf) ** 2) + wf2 * np.exp(-dx / lf) + ws1 * (1.0 + s) * np.exp(-s) + ws2 * np.exp(-ds / ls)
        if not te:
            K[np.diag_indices(n)] += noise + 1e-4
        return K

    def nll(th):
        try:
            L = np.linalg.cholesky(build_K(th, False))
            a = np.linalg.solve(L.T, np.linalg.solve(L, yz))
            return 0.5 * float(np.dot(yz, a)) + float(np.sum(np.log(np.diag(L)))) + 0.03 * float(th[2]**2 + th[5]**2)
        except np.linalg.LinAlgError:
            return 1e9

    x0 = np.array([-0.8, -0.5, 0.0, -0.8, -1.2, -0.9, -1.0])
    bnds = [(-6, 3), (-6, 3), (-2.0, 2.5), (-6, 3), (-6, 3), (-3.0, 2.0), (-4.0, 2.0)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 60})
    L = np.linalg.cholesky(build_K(res.x, False))
    a = np.linalg.solve(L.T, np.linalg.solve(L, yz))
    p = (build_K(res.x, True) @ a) * ys + ym
    Linv = np.linalg.solve(L, np.eye(n))
    loo = (yz - a / np.sum(Linv ** 2, axis=0)) * ys + ym
    return loo, p


def make_buf100(xy, n_reps=5, seed=202611):
    dmat = np.sqrt(np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=2))
    clusters = fcluster(linkage(xy, method="ward"), t=20, criterion="maxclust")
    uc = np.unique(clusters)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_reps):
        perm = rng.permutation(uc)
        c2f = {c: i % 5 for i, c in enumerate(perm)}
        fa = np.array([c2f[c] for c in clusters])
        reps.append([((fa != k) & (dmat[:, fa == k].min(axis=1) >= 100.0), fa == k, clusters) for k in range(5)])
    return reps


def main():
    t0 = time.time()
    sp = importlib.util.spec_from_file_location("m08i", str(WORK_DIR / "code" / "08i_suining_multiseason_060.py"))
    m08i = importlib.util.module_from_spec(sp); sp.loader.exec_module(m08i)
    tbl = pd.read_csv(DATA_BASE / "annual_v3" / "analysis_table.csv")
    sn = tbl[tbl["site"].str.lower() == "suining"].reset_index(drop=True)
    y = sn["soc_g_kg"].to_numpy(float)
    suites, xy = m08i.build_features(sn)

    configs = {
        "Mappable_QABC_10m+6win+OGC": (suites["S2_QABC_10m+6win"][0], suites["S2_QABC_10m+6win"][1]),
        "Full_QABC+6w+4yrS2+L8+AE1720": (suites["S9_ALL_QABC+6w+4yr+AE"][0], suites["S9_ALL_QABC+6w+4yr+AE"][1]),
    }
    buf_reps = make_buf100(xy, 5)
    out = {}
    for cname, (X, Xgp) in configs.items():
        out[cname] = {}
        for mode in ("Buf100", "Rand5", "Rand10"):
            r_rf, r_et, r_gp, r_bl = [], [], [], []
            oof_bl = []
            for rep in range(5):
                seed = 2026 + rep * 37
                if mode == "Buf100":
                    splits = buf_reps[rep]
                else:
                    kf = 5 if mode == "Rand5" else 10
                    idx = np.arange(len(y))
                    splits = [(~np.isin(idx, te), np.isin(idx, te), idx) for _, te in KFold(kf, shuffle=True, random_state=seed).split(y)]
                prf, pet, pgp, pbl = (np.zeros(len(y)) for _ in range(4))
                for k, (tr, te, grp) in enumerate(splits):
                    med = np.nanmedian(X[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
                    Xtr, Xte = np.where(np.isfinite(X[tr]), X[tr], med), np.where(np.isfinite(X[te]), X[te], med)
                    medg = np.nanmedian(Xgp[tr], axis=0); medg = np.where(np.isfinite(medg), medg, 0.0)
                    Xgtr, Xgte = np.where(np.isfinite(Xgp[tr]), Xgp[tr], medg), np.where(np.isfinite(Xgp[te]), Xgp[te], medg)

                    rf = RandomForestRegressor(350, min_samples_leaf=2, max_features=0.35, random_state=seed + k, n_jobs=2).fit(Xtr, y[tr])
                    et = ExtraTreesRegressor(350, min_samples_leaf=2, max_features=0.35, random_state=seed + k, n_jobs=2).fit(Xtr, y[tr])
                    prf[te], pet[te] = rf.predict(Xte), et.predict(Xte)

                    # Fold-safe RF importance on Xgp for Gain-Weighted GP!
                    rfg = RandomForestRegressor(200, min_samples_leaf=2, max_features=0.35, random_state=seed + k, n_jobs=2).fit(Xgtr, y[tr])
                    gw = rfg.feature_importances_ + 1e-5
                    _, pgp[te] = fit_gwgp_suining(Xgtr, y[tr], xy[tr], Xgte, xy[te], gw, power=0.65)
                    pbl[te] = 0.42 * prf[te] + 0.23 * pet[te] + 0.35 * pgp[te]

                oof_bl.append(pbl)
                r_rf.append(metrics_lib.regression_metrics(y, prf)["r2"])
                r_et.append(metrics_lib.regression_metrics(y, pet)["r2"])
                r_gp.append(metrics_lib.regression_metrics(y, pgp)["r2"])
                r_bl.append(metrics_lib.regression_metrics(y, pbl)["r2"])
            mo = metrics_lib.regression_metrics(y, np.mean(oof_bl, axis=0))
            out[cname][mode] = {
                "rf_r2": round(float(np.mean(r_rf)), 4), "et_r2": round(float(np.mean(r_et)), 4),
                "gwgp_r2": round(float(np.mean(r_gp)), 4), "blend_r2_mean": round(float(np.mean(r_bl)), 4),
                "blend_r2_sd": round(float(np.std(r_bl)), 4),
                "blend_mean_oof": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in mo.items()},
            }
            print(f"  {cname:30s} [{mode:6s}] | RF={np.mean(r_rf):.4f} ET={np.mean(r_et):.4f} GWGP={np.mean(r_gp):.4f} | BLEND={np.mean(r_bl):.4f}±{np.std(r_bl):.3f} (meanOOF R2={mo['r2']:.4f}, MAE={mo['mae']:.3f}, CCC={mo['ccc']:.3f})")

    out_p = WORK_DIR / "results" / "08u_suining_gwgp.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
