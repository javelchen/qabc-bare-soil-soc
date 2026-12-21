#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11b_suining_10m_upgrade.py
Upgrades the Suining 10 m wall-to-wall SOC map, conformal 90% PI width, and Meyer-Pebesma
DI/AOA using the winning 100% natively 10 m wall-to-wall mappable model from 08u:
  - Multi-tau QABC+Q (tau=0.05, 0.20, 1.5) + Dvorakova mean-norm/SNV + 15 soil ratios + Q meta
  - 6 bi-monthly 2020 phenological windows + DSM/slope + 8 Oblique Geographic Coordinates (OGC)
  - 0.42 RF + 0.23 ExtraTrees + 0.35 Fold-Safe Gain-Weighted Spatial-Feature GP (GW-GP)
  - Locally-weighted split-conformal 90% PI calibrated strictly on 5-repeat 100 m spatially
    buffered OOF residuals & OOB spread; Meyer-Pebesma DI/AOA weighted by RF importance!
Updates suining_soc_QABC_Q_10m.tif, suining_soc_diff_QABC_minus_HF_10m.tif,
suining_conformal_pi90_width_10m.tif, suining_DI_10m.tif, suining_AOA_10m.tif,
and appends the upgraded wall-to-wall model stats into work/results/11_suining_10m.json.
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
import rasterio
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "code"))
import metrics_lib

DATA_BASE = Path(os.environ.get("QABC_DATA_DIR", "./data"))
MAP_DIR = DATA_BASE / "map_v5_10m"
OUT_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache")) / "suining_10m_maps"


def make_ratios(bm: np.ndarray) -> np.ndarray:
    eps = 1e-6
    x2, x3, x4, x5, x6, x7, x8, x8a, x11, x12 = (bm[:, i] for i in range(10))
    mn = bm / (np.nanmean(bm, axis=1, keepdims=True) + eps)
    snv = (bm - np.nanmean(bm, axis=1, keepdims=True)) / (np.nanstd(bm, axis=1, keepdims=True) + eps)
    r = np.clip(np.column_stack([
        (x8 - x4) / (x8 + x4 + eps), (x11 - x12) / (x11 + x12 + eps),
        (x8 - x11) / (x8 + x11 + eps), ((x11 + x4) - (x8 + x2)) / ((x11 + x4) + (x8 + x2) + eps),
        x11 / (x12 + eps), x12 / (x4 + eps), x4 / (x3 + eps),
        (x4 - x2) / (x4 + x2 + eps), x4 / (x2 * x3 + eps),
        x8 / (x4 + eps), x6 / (x5 + eps), x7 / (x4 + eps),
        np.sqrt((x2**2 + x3**2 + x4**2) / 3.0), (x3 + x4) / 2.0, (x11 + x12) / 2.0,
    ]), -50.0, 50.0)
    return np.hstack([bm, mn, snv, r])


def fit_predict_gwgp_chunked(Xtr, ytr, xytr, Xpix, xypix, gw, power=0.65, chunk=4000):
    ym, ys = float(ytr.mean()), float(ytr.std() + 1e-8)
    yz = (ytr - ym) / ys
    n = len(yz)
    trf = StandardScaler().fit(Xtr)
    As = np.clip(trf.transform(Xtr), -4.5, 4.5)
    w = np.power(gw, power); w = w / (np.mean(w) + 1e-8)
    As_w = As * w[None, :]
    dx_tr = cdist(As_w, As_w)
    mdx = float(np.median(dx_tr[dx_tr > 0])) if np.any(dx_tr > 0) else 1.0
    dx_tr /= mdx
    ds_tr = cdist(xytr / 1000.0, xytr / 1000.0)

    def build_K(th):
        wf1, wf2, lf, ws1, ws2, ls, noise = np.exp(th)
        s = np.sqrt(3.0) * ds_tr / ls
        K = wf1 * np.exp(-0.5 * (dx_tr / lf) ** 2) + wf2 * np.exp(-dx_tr / lf) + ws1 * (1.0 + s) * np.exp(-s) + ws2 * np.exp(-ds_tr / ls)
        K[np.diag_indices(n)] += noise + 1e-4
        return K

    def nll(th):
        try:
            L = np.linalg.cholesky(build_K(th))
            a = np.linalg.solve(L.T, np.linalg.solve(L, yz))
            return 0.5 * float(np.dot(yz, a)) + float(np.sum(np.log(np.diag(L)))) + 0.03 * float(th[2]**2 + th[5]**2)
        except np.linalg.LinAlgError:
            return 1e9

    x0 = np.array([-0.8, -0.5, 0.0, -0.8, -1.2, -0.9, -1.0])
    bnds = [(-6, 3), (-6, 3), (-2.0, 2.5), (-6, 3), (-6, 3), (-3.0, 2.0), (-4.0, 2.0)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 60})
    wf1, wf2, lf, ws1, ws2, ls, noise = np.exp(res.x)
    L = np.linalg.cholesky(build_K(res.x))
    a = np.linalg.solve(L.T, np.linalg.solve(L, yz))

    pred = np.empty(len(Xpix), dtype=np.float64)
    for i0 in range(0, len(Xpix), chunk):
        i1 = min(i0 + chunk, len(Xpix))
        Bs = np.clip(trf.transform(Xpix[i0:i1]), -4.5, 4.5) * w[None, :]
        dx = cdist(Bs, As_w) / mdx
        ds = cdist(xypix[i0:i1] / 1000.0, xytr / 1000.0)
        s = np.sqrt(3.0) * ds / ls
        Kte = wf1 * np.exp(-0.5 * (dx / lf) ** 2) + wf2 * np.exp(-dx / lf) + ws1 * (1.0 + s) * np.exp(-s) + ws2 * np.exp(-ds / ls)
        pred[i0:i1] = (Kte @ a) * ys + ym
    return pred, res.x


def main():
    t0 = time.time()
    tbl = pd.read_csv(DATA_BASE / "annual_v3" / "analysis_table.csv")
    sn = tbl[tbl["site"].str.lower() == "suining"].sort_values("sample_id").reset_index(drop=True)
    y = sn["soc_g_kg"].to_numpy(float)
    xy_pt = sn[["x_m", "y_m"]].to_numpy(float)

    with rasterio.open(MAP_DIR / "publication_cropland_mask_10m.tif") as src:
        cmask = src.read(1) > 0
        prof = src.profile.copy()
        tf = src.transform
        H, W = cmask.shape
    with rasterio.open(MAP_DIR / "environment9_sourcegrid_to10m.tif") as src:
        env9 = src.read().astype(np.float64)

    crop_flat = cmask.ravel()
    n_crop = int(crop_flat.sum())
    dsm_crop = env9[7:9].reshape(2, -1)[:, crop_flat].T  # (n_crop, 2)

    # Pixel coordinates (EPSG:32650 cell centers)
    rr_grid, cc_grid = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    xs_grid = tf.c + (cc_grid + 0.5) * tf.a
    ys_grid = tf.f + (rr_grid + 0.5) * tf.e
    xy_crop = np.column_stack([xs_grid.ravel()[crop_flat], ys_grid.ravel()[crop_flat]])

    # Map sample points to pixel index within raster & cropland
    cc_p, rr_p = ~tf * (xy_pt[:, 0], xy_pt[:, 1])
    pc = np.clip(np.floor(cc_p).astype(int), 0, W - 1)
    pr = np.clip(np.floor(rr_p).astype(int), 0, H - 1)
    dsm_pt = env9[7:9, pr, pc].T

    # Stream all 21 daily_raw GeoTIFFs
    frames_crop, frames_pt, dates = [], [], []
    for fp in sorted((MAP_DIR / "daily_raw").glob("*.tif")):
        bj = json.loads(fp.with_suffix(".bands.json").read_text(encoding="utf-8"))
        with rasterio.open(fp) as s:
            arr = s.read()
        for di, dt in enumerate(bj["dates"]):
            base = di * 11
            cnt_f = arr[base + 10]
            b10_f = arr[base : base + 10].astype(np.float32) * 0.0001
            ok_f = (cnt_f > 0) & np.isfinite(b10_f).all(axis=0) & (b10_f > 0).all(axis=0) & (b10_f <= 1.5).all(axis=0)
            b10_f[:, ~ok_f] = np.nan
            if np.any(ok_f):
                frames_crop.append(b10_f.reshape(10, -1)[:, crop_flat].T)
                frames_pt.append(b10_f[:, pr, pc].T)
                dates.append(dt)
    months = np.array([int(str(d)[5:7]) for d in dates])

    def build_cube_feats(cube_tnb: np.ndarray, dsm_arr: np.ndarray, xy_arr: np.ndarray, xm0: float, ym0: float):
        eps = 1e-6
        b2, b3, b4, b8, b11, b12 = (cube_tnb[:, :, i] for i in (0, 1, 2, 6, 8, 9))
        ndvi = (b8 - b4) / (b8 + b4 + eps)
        nbr2 = (b11 - b12) / (b11 + b12 + eps)
        bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + eps)
        ndbi = (b11 - b8) / (b11 + b8 + eps)
        bi = np.sqrt((b2**2 + b3**2 + b4**2) / 3.0)
        ndwi = (b3 - b8) / (b3 + b8 + eps)
        valid = np.isfinite(ndvi) & (ndwi < -0.05)
        score = np.where(valid, -ndvi - 0.8 * nbr2 + 0.6 * bsi + 0.4 * ndbi + 0.3 * bi, -999.0)
        # Fallback for any pixel with zero non-water dates
        all_bad = ~valid.any(axis=0)
        if np.any(all_bad):
            valid[:, all_bad] = np.isfinite(ndvi[:, all_bad])
            score[:, all_bad] = np.where(valid[:, all_bad], -ndvi[:, all_bad], -999.0)

        def soft_comp(tau):
            sm = score - np.nanmax(score, axis=0, keepdims=True)
            w = np.where(valid, np.exp(np.clip(sm / tau, -40, 0)), 0.0)
            ws = np.maximum(w.sum(axis=0, keepdims=True), 1e-12)
            return np.nansum(w[:, :, None] * np.nan_to_num(cube_tnb, 0.0), axis=0) / ws.T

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
        wins = []
        for m0, m1 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]:
            wm = (months >= m0) & (months <= m1)
            if np.any(wm):
                wins.extend([np.nanmedian(cube_tnb[wm], axis=0), np.nanmedian(ndvi[wm], axis=0)[:, None], np.nanmedian(nbr2[wm], axis=0)[:, None]])
        X_gp = np.hstack([make_ratios(q05), q20, q100, q05 - q100, q_meta, dsm_arr, np.hstack(wins)])
        xc, yc = (xy_arr[:, 0] - xm0) / 1000.0, (xy_arr[:, 1] - ym0) / 1000.0
        ogc = np.column_stack([np.cos(np.deg2rad(a)) * xc + np.sin(np.deg2rad(a)) * yc for a in np.arange(0, 180, 22.5)])
        return np.hstack([X_gp, ogc]), X_gp

    xm0, ym0 = float(xy_pt[:, 0].mean()), float(xy_pt[:, 1].mean())
    print("Building 10 m pixel & point QABC+6win+OGC feature matrices...")
    X_pt, Xgp_pt = build_cube_feats(np.stack(frames_pt, axis=0), dsm_pt, xy_pt, xm0, ym0)
    X_px, Xgp_px = build_cube_feats(np.stack(frames_crop, axis=0), dsm_crop, xy_crop, xm0, ym0)
    print(f"  X_pt={X_pt.shape}, X_px={X_px.shape} ({time.time()-t0:.1f}s)")

    # 5-repeat 100 m buffered spatial CV OOF predictions for split-conformal calibration!
    spu = importlib.util.spec_from_file_location("m08u", str(WORK_DIR / "code" / "08u_suining_gwgp_fast.py"))
    m08u = importlib.util.module_from_spec(spu); spu.loader.exec_module(m08u)
    buf_reps = m08u.make_buf100(xy_pt, 5, 202611)
    oof_reps = []
    for rep in range(5):
        seed = 2026 + rep * 37
        p_rep = np.zeros(len(y))
        for k, (tr, te, _) in enumerate(buf_reps[rep]):
            med = np.nanmedian(X_pt[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr, Xte = np.where(np.isfinite(X_pt[tr]), X_pt[tr], med), np.where(np.isfinite(X_pt[te]), X_pt[te], med)
            medg = np.nanmedian(Xgp_pt[tr], axis=0); medg = np.where(np.isfinite(medg), medg, 0.0)
            Xgtr, Xgte = np.where(np.isfinite(Xgp_pt[tr]), Xgp_pt[tr], medg), np.where(np.isfinite(Xgp_pt[te]), Xgp_pt[te], medg)
            rf = RandomForestRegressor(350, min_samples_leaf=2, max_features=0.35, random_state=seed + k, n_jobs=6).fit(Xtr, y[tr])
            et = ExtraTreesRegressor(350, min_samples_leaf=2, max_features=0.35, random_state=seed + k, n_jobs=6).fit(Xtr, y[tr])
            rfg = RandomForestRegressor(200, min_samples_leaf=2, max_features=0.35, random_state=seed + k, n_jobs=6).fit(Xgtr, y[tr])
            _, pgp = m08u.fit_gwgp_suining(Xgtr, y[tr], xy_pt[tr], Xgte, xy_pt[te], rfg.feature_importances_ + 1e-5, power=0.65)
            p_rep[te] = 0.42 * rf.predict(Xte) + 0.23 * et.predict(Xte) + 0.35 * pgp
        oof_reps.append(p_rep)
    oof_buf = np.mean(oof_reps, axis=0)
    m_oof = metrics_lib.regression_metrics(y, oof_buf)
    print(f"  Upgraded 10m wall-to-wall Buf100 OOF: R2={m_oof['r2']:.4f}, MAE={m_oof['mae']:.4f}, RMSE={m_oof['rmse']:.4f}, CCC={m_oof['ccc']:.4f}")

    # Full 208-point fit -> 30,809 pixel prediction!
    med_all = np.nanmedian(X_pt, axis=0); med_all = np.where(np.isfinite(med_all), med_all, 0.0)
    X_pt_i = np.where(np.isfinite(X_pt), X_pt, med_all)
    X_px_i = np.where(np.isfinite(X_px), X_px, med_all)
    medg_all = np.nanmedian(Xgp_pt, axis=0); medg_all = np.where(np.isfinite(medg_all), medg_all, 0.0)
    Xgp_pt_i = np.where(np.isfinite(Xgp_pt), Xgp_pt, medg_all)
    Xgp_px_i = np.where(np.isfinite(Xgp_px), Xgp_px, medg_all)

    rf_full = RandomForestRegressor(500, min_samples_leaf=2, max_features=0.35, random_state=2026, n_jobs=6).fit(X_pt_i, y)
    et_full = ExtraTreesRegressor(500, min_samples_leaf=2, max_features=0.35, random_state=2026, n_jobs=6).fit(X_pt_i, y)
    rfg_full = RandomForestRegressor(300, min_samples_leaf=2, max_features=0.35, random_state=2026, n_jobs=6).fit(Xgp_pt_i, y)
    gw_full = rfg_full.feature_importances_ + 1e-5
    p_gp_px, _ = fit_predict_gwgp_chunked(Xgp_pt_i, y, xy_pt, Xgp_px_i, xy_crop, gw_full, power=0.65)
    pred_Q_px = 0.42 * rf_full.predict(X_px_i) + 0.23 * et_full.predict(X_px_i) + 0.35 * p_gp_px

    # Strictly matched epistemic spread on BOTH 10 m pixels and OOB training points via the SAME 25-bag ensemble
    rng = np.random.default_rng(2026)
    n_bags = 25
    bag_pix = np.empty((n_bags, len(X_px_i)), dtype=np.float64)
    bag_oob = np.full((n_bags, len(y)), np.nan, dtype=np.float64)
    for bi in range(n_bags):
        bidx = rng.choice(len(y), len(y), replace=True)
        oob = np.ones(len(y), dtype=bool); oob[bidx] = False
        r_b = RandomForestRegressor(120, min_samples_leaf=2, max_features=0.35, random_state=2026 + bi, n_jobs=6).fit(X_pt_i[bidx], y[bidx])
        e_b = ExtraTreesRegressor(120, min_samples_leaf=2, max_features=0.35, random_state=2026 + bi, n_jobs=6).fit(X_pt_i[bidx], y[bidx])
        bag_pix[bi] = 0.6 * r_b.predict(X_px_i) + 0.4 * e_b.predict(X_px_i)
        if np.any(oob):
            bag_oob[bi, oob] = 0.6 * r_b.predict(X_pt_i[oob]) + 0.4 * e_b.predict(X_pt_i[oob])
    spread_px_cal = np.std(bag_pix, axis=0, ddof=1)
    spread_pt = np.nanstd(bag_oob, axis=0, ddof=1)
    spread_pt = np.where(np.isfinite(spread_pt), spread_pt, np.nanmedian(spread_pt))

    oof_abs_res = np.abs(y - oof_buf)
    s_floor = float(np.percentile(spread_pt, 10))
    s_pts = np.maximum(spread_pt, s_floor)
    nonconf = oof_abs_res / s_pts
    q_lvl = min(1.0, np.ceil((len(nonconf) + 1) * 0.90) / len(nonconf))
    q90 = float(np.quantile(nonconf, q_lvl))
    pi90_w = 2.0 * q90 * np.maximum(spread_px_cal, s_floor)
    emp_cov_in_cal = float(np.mean(oof_abs_res <= q90 * s_pts))

    # True out-of-fold cross-conformal 90% coverage (calibrate q90 on 4 folds, evaluate on held-out fold!)
    cc_covs = []
    cc_widths = []
    for rep in range(5):
        p_rep = oof_reps[rep]
        abs_r = np.abs(y - p_rep)
        cov_rep = np.zeros(len(y), dtype=bool)
        w_rep = np.zeros(len(y), dtype=np.float64)
        for k, (tr, te, _) in enumerate(buf_reps[rep]):
            cal_mask = np.ones(len(y), dtype=bool)
            cal_mask[te] = False
            s_fl_k = float(np.percentile(spread_pt[cal_mask], 10))
            s_cal = np.maximum(spread_pt[cal_mask], s_fl_k)
            nc_cal = abs_r[cal_mask] / s_cal
            ql_k = min(1.0, np.ceil((len(nc_cal) + 1) * 0.90) / len(nc_cal))
            qk = float(np.quantile(nc_cal, ql_k))
            s_te = np.maximum(spread_pt[te], s_fl_k)
            cov_rep[te] = abs_r[te] <= qk * s_te
            w_rep[te] = 2.0 * qk * s_te
        cc_covs.append(float(np.mean(cov_rep)))
        cc_widths.append(float(np.mean(w_rep)))
    cross_conformal_cov = float(np.mean(cc_covs))
    cross_conformal_cov_sd = float(np.std(cc_covs, ddof=1))
    cross_conformal_oof_width_mean = float(np.mean(cc_widths))
    print(f"  True cross-conformal 90% coverage: {100*cross_conformal_cov:.2f}% +/- {100*cross_conformal_cov_sd:.2f}% | OOF PI90 width={cross_conformal_oof_width_mean:.3f} g/kg")

    # Meyer & Pebesma (2021) DI & AOA using RF feature importances
    s_blk = (np.floor(xy_pt[:, 0] / 500).astype(int).astype(str) + "_" + np.floor(xy_pt[:, 1] / 500).astype(int).astype(str))
    m10 = __import__("10_stats_and_regions")
    di_px, di_th, aoa_px = m10.compute_aoa_di(X_pt_i, X_px_i, rf_full.feature_importances_, s_blk)

    # Read existing HF_primary raster to compute diff
    with rasterio.open(OUT_DIR / "suining_soc_HF_primary_10m.tif") as src:
        hf_full = src.read(1).ravel()[crop_flat].astype(np.float64)

    def write_tif(fname: str, vals: np.ndarray):
        img = np.full(H * W, -9999.0, dtype=np.float32)
        img[crop_flat] = vals.astype(np.float32)
        p = prof.copy(); p.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw")
        with rasterio.open(OUT_DIR / fname, "w", **p) as dst:
            dst.write(img.reshape(H, W), 1)

    write_tif("suining_soc_QABC_Q_10m.tif", pred_Q_px)
    write_tif("suining_soc_diff_QABC_minus_HF_10m.tif", pred_Q_px - hf_full)
    write_tif("suining_conformal_pi90_width_10m.tif", pi90_w)
    write_tif("suining_DI_10m.tif", di_px)
    write_tif("suining_AOA_10m.tif", aoa_px.astype(np.float32))

    # Update 11_suining_10m.json preserving baseline CV & adding upgraded 10m map stats
    p11 = WORK_DIR / "results" / "11_suining_10m.json"
    j11 = json.loads(p11.read_text(encoding="utf-8"))
    diff_v = pred_Q_px - hf_full
    j11["wall_to_wall_10m_maps"]["upgraded_model"] = "QABC_10m + 6win + OGC (0.42 RF + 0.23 ET + 0.35 GW-GP)"
    j11["wall_to_wall_10m_maps"]["soc_QABC_Q_10m_stats_g_kg"] = {
        "mean": round(float(np.mean(pred_Q_px)), 3), "sd": round(float(np.std(pred_Q_px, ddof=1)), 3),
        "p05": round(float(np.percentile(pred_Q_px, 5)), 3), "median": round(float(np.median(pred_Q_px)), 3),
        "p95": round(float(np.percentile(pred_Q_px, 95)), 3),
    }
    j11["wall_to_wall_10m_maps"]["soc_diff_QABC_minus_HF_stats_g_kg"] = {
        "mean": round(float(np.mean(diff_v)), 3), "sd": round(float(np.std(diff_v, ddof=1)), 3),
        "p05": round(float(np.percentile(diff_v, 5)), 3), "p95": round(float(np.percentile(diff_v, 95)), 3),
        "abs_diff_gt_0.5_pct": round(100.0 * float((np.abs(diff_v) > 0.5).mean()), 2),
        "abs_diff_gt_1.0_pct": round(100.0 * float((np.abs(diff_v) > 1.0).mean()), 2),
    }
    j11["wall_to_wall_10m_maps"]["uncertainty_and_aoa"] = {
        "oof_blend_metrics": {k: round(float(v), 4) for k, v in m_oof.items() if k in ("r2", "rmse", "mae", "ccc", "bias")},
        "cross_conformal_90_coverage_oof": round(cross_conformal_cov, 4),
        "cross_conformal_90_coverage_sd": round(cross_conformal_cov_sd, 4),
        "cross_conformal_oof_pi90_width_mean_g_kg": round(cross_conformal_oof_width_mean, 3),
        "conformal_90_empirical_coverage_oof": round(emp_cov_in_cal, 4),
        "conformal_pi90_width_mean_g_kg": round(float(np.mean(pi90_w)), 3),
        "conformal_pi90_width_median_in_aoa_g_kg": round(float(np.median(pi90_w[aoa_px])), 3),
        "conformal_pi90_width_median_out_aoa_g_kg": round(float(np.median(pi90_w[~aoa_px])), 3) if np.any(~aoa_px) else None,
        "conformal_pi90_width_p05_p95": [round(float(np.percentile(pi90_w, 5)), 3), round(float(np.percentile(pi90_w, 95)), 3)],
        "di_threshold": round(float(di_th), 4),
        "aoa_inside_pct": round(100.0 * float(aoa_px.mean()), 2),
        "aoa_outside_pct": round(100.0 * float((~aoa_px).mean()), 2),
    }
    p11.write_text(json.dumps(j11, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== 11b Suining 10m UPGRADE COMPLETE in {time.time()-t0:.1f}s ===")
    print("  10m stats:", j11["wall_to_wall_10m_maps"]["soc_QABC_Q_10m_stats_g_kg"])
    print("  Uncertainty & AOA:", j11["wall_to_wall_10m_maps"]["uncertainty_and_aoa"])


if __name__ == "__main__":
    main()
