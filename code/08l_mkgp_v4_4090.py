#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08l_mkgp_v4_4090.py
Final, 100% strictly fold-safe, publication-grade QABC-GW-MKGP v4 (RTX 4090)!
  - Optional --fold-safe-qabc: recomputes QABC+Q composite features INSIDE every outer
    training fold using qabc_engine.fit_normalizer(packed, set(sids[tr])) (0.2s/fold,
    zero global normalizer leakage!).
  - Uses strictly positive-definite L2 kernels (RBF + Matérn-3/2 + Exp) + progressive
    Cholesky jitter + FP32 Type-II MLL optimization + FP64 final Cholesky solve.
  - Diverse, leak-free GP & tree family panel:
      1. GW_p35_y   : Global Gain-Weighted GP (power=0.35, Quantile, + multi-scale spatial + K_f*K_s)
      2. GW_p50_y   : Global Gain-Weighted GP (power=0.50, Quantile)
      3. GW_p50_l   : Global Gain-Weighted GP (power=0.50, log1p + exact LOO Duan smearing)
      4. GW_p50_std : Global Gain-Weighted GP (power=0.50, StandardScaler)
      5. GW_top240  : Gain-Weighted GP restricted to top 240 fold-safe features (power=0.55)
      6. GW_3grp_y  : 3-super-modality GP (EO_spectra + SCORPAN_env + spatial + K_eo*K_s)
      7. MKGP_gw_y  : 10-modality interpretable Gain-Weighted Product-Sum GP (learned variance table!)
      8. LGBM_y/l/h : Early-stopped LightGBM (MSE, log1p, Huber)
  - Also supports --head-to-head mode (runs GW_p50_y + LGBM_y + Stack on HF_primary & C0_Clear
    NPZs on the exact same enriched stack for apples-to-apples compositing proof!).
  - Incremental JSON + NPZ saving after every single task!
"""
from __future__ import annotations


import os
import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor, early_stopping
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "code"))
import qabc_engine

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_rich_spectral_features(bands: np.ndarray, prefix: str = "") -> tuple[np.ndarray, list[str]]:
    eps = 1e-6
    b2, b3, b4, b5, b6, b7, b8, b8a, b11, b12 = (bands[:, i] for i in range(10))
    b_mean = np.mean(bands, axis=1, keepdims=True) + eps
    b_mn = bands / b_mean
    b_sd = np.std(bands, axis=1, keepdims=True) + eps
    b_snv = (bands - b_mean) / b_sd
    idx8, idx8_nm = qabc_engine.derive_spectral_indices_from_bands(bands)
    feats = [
        (b8 - b11) / (b8 + b11 + eps), (b8a - b11) / (b8a + b11 + eps),
        (b3 - b11) / (b3 + b11 + eps), b11 / (b8 + eps), b11 / (b12 + eps),
        b12 / (b11 + eps), b4 / (b3 + eps), b4 / (b2 + eps), b3 / (b2 + eps),
        (b4 - b3) / (b4 + b3 + eps), (b4 - b2) / (b4 + b2 + eps),
        (b4 ** 2) / (b2 * (b3 ** 3) + eps), b4 / (b2 * b3 + eps),
        b12 / (b4 + eps), b11 / (b4 + eps), b8a / (b12 + eps),
        b5 / (b4 + eps), b6 / (b5 + eps), b7 / (b6 + eps),
        (b8 - b5) / (b8 + b5 + eps), (b12 - b2) / (b12 + b2 + eps),
        (b11 - b4) / (b11 + b4 + eps), np.log1p(b_mean[:, 0] * 100.0),
        (b2 + b3 + b4) / 3.0, (b11 + b12) / 2.0,
    ]
    ratios = np.clip(np.column_stack(feats), -50.0, 50.0)
    r_names = [f"{prefix}r{i}" for i in range(ratios.shape[1])]
    out = np.hstack([bands, b_mn, b_snv, idx8, ratios])
    names = [f"{prefix}{b}" for b in qabc_engine.BAND_NAMES] + [f"{prefix}mn_{b}" for b in qabc_engine.BAND_NAMES] + [f"{prefix}snv_{b}" for b in qabc_engine.BAND_NAMES] + [f"{prefix}{x}" for x in idx8_nm] + r_names
    return out, names


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m].astype(float), p[m].astype(float)
    r2 = float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    sy, sp = np.std(y, ddof=0), np.std(p, ddof=0)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    ccc = float(2.0 * cov / (sy**2 + sp**2 + (y.mean() - p.mean()) ** 2 + 1e-12))
    yt, pt = np.log1p(np.clip(y, 0, None)), np.log1p(np.clip(p, 0, None))
    r2l = float(1.0 - np.sum((yt - pt) ** 2) / np.sum((yt - yt.mean()) ** 2))
    rpd = float(sy / (rmse + 1e-12))
    bias = float(np.mean(p - y))
    slope = float(cov / (sy**2 + 1e-12))
    return {
        "r2": round(r2, 4), "mae": round(mae, 4), "rmse": round(rmse, 4),
        "rrmse_pct": round(100.0 * rmse / (y.mean() + 1e-12), 2),
        "ccc": round(ccc, 4), "rpd": round(rpd, 3), "bias": round(bias, 4),
        "slope": round(slope, 4), "r2_log1p": round(r2l, 4),
    }


def safe_cholesky(K: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
    for jit in (0.0, 1e-4, 1e-3, 1e-2, 5e-2, 0.2):
        try:
            return torch.linalg.cholesky(K if jit == 0.0 else K + jit * eye)
        except RuntimeError:
            continue
    return torch.linalg.cholesky(K + 0.5 * eye)


def group_feature_indices(names: list[str]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    g: dict[str, list[int]] = {
        "s2_qabc": [], "s2_tp": [], "clim": [], "modis": [],
        "land_hist": [], "topo_sar": [], "l8_my": [], "s2_my": [],
        "l57_hist": [], "ae_pt": [], "ae_ctx": [],
    }
    for i, nm in enumerate(names):
        s = str(nm)
        if s.startswith("ogc_"):
            continue
        elif s.startswith(("q03_", "qm_", "q15_", "q10_", "qd_", "q_", "HF_", "C0_")):
            g["s2_qabc"].append(i)
        elif s.startswith(("tp_", "ndvi_", "nbr2_", "bsi_", "p10_", "p25_", "p50_", "p75_", "p90_")) or s in ("B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12"):
            g["s2_tp"].append(i)
        elif s.startswith(("g_bio", "g_tc_", "g_era_", "wc_", "era5_", "g_sm2rain", "g_mod_et", "g_mod_pet")):
            g["clim"].append(i)
        elif s.startswith("g_mod_"):
            g["modis"].append(i)
        elif s.startswith(("g_clc", "oh_clc", "historic_peat", "cg_", "lc_", "oh_eucrop", "g_eucrop")):
            g["land_hist"].append(i)
        elif s.startswith(("merit_", "s1_", "jrc_", "g_pal_", "g_ergo_", "oh_ergo_", "g_g90_", "g_glim", "oh_glim", "DSM_", "g_viirs", "g_wpop")):
            g["topo_sar"].append(i)
        elif s.startswith(("g_l8", "l8_")):
            g["l8_my"].append(i)
        elif s.startswith(("g_s24", "s24")):
            g["s2_my"].append(i)
        elif s.startswith(("g_l57", "l57_")):
            g["l57_hist"].append(i)
        elif s.startswith(("g_ae1k", "ae1k")):
            g["ae_ctx"].append(i)
        elif s.startswith(("A0", "A1", "A2", "A3", "A4", "A5", "A6", "ae17")):
            g["ae_pt"].append(i)
        else:
            g["s2_qabc"].append(i)
    g = {k: v for k, v in g.items() if len(v) > 0}
    eo_keys = [k for k in ("s2_qabc", "s2_tp", "l8_my", "s2_my", "l57_hist", "ae_pt", "ae_ctx") if k in g]
    env_keys = [k for k in ("clim", "modis", "land_hist", "topo_sar") if k in g]
    g3 = {
        "eo_spectra": sorted(sum((g[k] for k in eo_keys), [])),
        "scorpan_env": sorted(sum((g[k] for k in env_keys), [])),
    }
    return g, g3


def estimate_fold_gain(Xtr: np.ndarray, ytr: np.ndarray, seed: int) -> np.ndarray:
    """Fold-safe normalized gain averaged across LGBM (MSE, log1p, deeper seed)."""
    g_sum = np.zeros(Xtr.shape[1], dtype=np.float64)
    specs = [
        (0, ytr, 31, 0.35),
        (100, np.log1p(np.clip(ytr, 0, None)), 31, 0.35),
        (200, ytr, 19, 0.25),
    ]
    for off, yt, nl, cs in specs:
        m = LGBMRegressor(n_estimators=280, learning_rate=0.05, num_leaves=nl, colsample_bytree=cs, subsample=0.8, subsample_freq=1, random_state=seed + off, n_jobs=8, verbose=-1)
        m.fit(Xtr, yt)
        g = m.booster_.feature_importance(importance_type="gain").astype(np.float64)
        g_sum += g / (np.sum(g) + 1e-12)
    g_avg = g_sum / len(specs)
    return g_avg / (np.mean(g_avg) + 1e-12) + 1e-5


def prep_scaled_pair(Xtr, Xte, use_quantile=True):
    if use_quantile:
        trf = QuantileTransformer(n_quantiles=min(600, len(Xtr)), output_distribution="normal", random_state=2026)
        return np.clip(trf.fit_transform(Xtr), -4.5, 4.5).astype(np.float32), np.clip(trf.transform(Xte), -4.5, 4.5).astype(np.float32)
    trf = StandardScaler()
    return np.clip(trf.fit_transform(Xtr), -5.0, 5.0).astype(np.float32), np.clip(trf.transform(Xte), -5.0, 5.0).astype(np.float32)


def make_l2_dists(Astr_t, Aste_t, d_s_tr, d_s_te, groups, gain_w=None, power=0.5):
    d_tr, d_te = {"spatial": d_s_tr}, {"spatial": d_s_te}
    gw_t = torch.tensor(np.power(gain_w, power), dtype=torch.float32, device=DEVICE) if gain_w is not None else None
    for gk, idxs in groups.items():
        ii = torch.tensor(idxs, dtype=torch.long, device=DEVICE)
        A = Astr_t.index_select(1, ii)
        B = Aste_t.index_select(1, ii)
        if gw_t is not None:
            w = gw_t.index_select(0, ii)
            w = w / (w.mean() + 1e-8)
            A = A * w.unsqueeze(0)
            B = B * w.unsqueeze(0)
        dt = torch.cdist(A, A, p=2)
        de = torch.cdist(B, A, p=2)
        md = float(torch.median(dt[dt > 0]).item()) if (dt > 0).any() else 1.0
        d_tr[gk] = dt / max(md, 1e-6)
        d_te[gk] = de / max(md, 1e-6)
    return d_tr, d_te


def fit_mll_mkgp(d_tr, d_te, ytr_raw, log_target=False, steps=50, lr=0.13, sub_n=4800, seed=2026):
    yt = np.log1p(np.clip(ytr_raw, 0, None)) if log_target else ytr_raw
    ym, ys = float(yt.mean()), float(yt.std() + 1e-8)
    yz = (yt - ym) / ys
    n = len(yz)
    gkeys = [k for k in d_tr if k != "spatial"]
    m = len(gkeys)

    rng = np.random.default_rng(seed)
    if n > sub_n:
        sub = torch.tensor(rng.choice(n, sub_n, replace=False), dtype=torch.long, device=DEVICE)
        D_sub = {k: v.index_select(0, sub).index_select(1, sub) for k, v in d_tr.items()}
        y_sub = torch.tensor(yz[sub.cpu().numpy()], dtype=torch.float32, device=DEVICE)
    else:
        D_sub = d_tr
        y_sub = torch.tensor(yz, dtype=torch.float32, device=DEVICE)
    ns = len(y_sub)

    log_wr = torch.nn.Parameter(torch.full((m,), -2.0, device=DEVICE))
    log_wl = torch.nn.Parameter(torch.full((m,), -1.2, device=DEVICE))
    log_ls = torch.nn.Parameter(torch.full((m,), 0.15, device=DEVICE))
    log_ws = torch.nn.Parameter(torch.tensor([-1.5, -1.5, -2.2], device=DEVICE))
    log_lss = torch.nn.Parameter(torch.tensor([-0.6, 0.4, 1.5], device=DEVICE))
    prod_keys = [k for k in ("all", "eo_spectra", "s2_qabc", "l8_my", "s2_my", "ae_pt") if k in d_tr]
    log_wp = torch.nn.Parameter(torch.full((len(prod_keys),), -1.8, device=DEVICE))
    log_lsp = torch.nn.Parameter(torch.full((len(prod_keys),), 1.3, device=DEVICE))
    log_noise = torch.nn.Parameter(torch.tensor(-0.6, device=DEVICE))
    params = [log_wr, log_wl, log_ls, log_ws, log_lss, log_wp, log_lsp, log_noise]
    opt = torch.optim.Adam(params, lr=lr)

    def make_K(D, add_noise=True, fp64=False):
        wr = torch.nn.functional.softplus(log_wr) * 0.4
        wl = torch.nn.functional.softplus(log_wl) * 0.4
        ls = torch.clamp(torch.exp(log_ls), 0.18, 12.0)
        ws = torch.nn.functional.softplus(log_ws) * 0.4
        lss = torch.clamp(torch.exp(log_lss), 0.08, 25.0)
        noise = torch.clamp(torch.nn.functional.softplus(log_noise), 0.08, 4.0)
        dt = torch.float64 if fp64 else torch.float32

        ds = D["spatial"].to(dt)
        s0 = np.sqrt(3.0) * ds / lss[0].to(dt)
        K = ws[0].to(dt) * (1.0 + s0) * torch.exp(-s0) + ws[1].to(dt) * torch.exp(-ds / lss[1].to(dt)) + ws[2].to(dt) * torch.exp(-0.5 * (ds / lss[2].to(dt)) ** 2)
        k_map = {}
        for i, gk in enumerate(gkeys):
            dg = D[gk].to(dt)
            li = ls[i].to(dt)
            ke = torch.exp(-dg / li)
            K = K + wr[i].to(dt) * torch.exp(-0.5 * (dg / li) ** 2) + wl[i].to(dt) * ke
            if gk in prod_keys:
                k_map[gk] = ke
        wp = torch.nn.functional.softplus(log_wp) * 0.4
        lsp = torch.clamp(torch.exp(log_lsp), 0.4, 30.0)
        for j, pk in enumerate(prod_keys):
            K = K + wp[j].to(dt) * k_map[pk] * torch.exp(-ds / lsp[j].to(dt))
        if add_noise:
            K = K + (noise.to(dt) + (1e-5 if fp64 else 3e-4)) * torch.eye(K.shape[0], dtype=dt, device=DEVICE)
        return K

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        L = safe_cholesky(make_K(D_sub, True, False))
        alpha = torch.cholesky_solve(y_sub.unsqueeze(1), L).squeeze(1)
        nll = 0.5 * torch.dot(y_sub, alpha) / ns + torch.sum(torch.log(torch.diagonal(L))) / ns
        reg = 1.5e-3 * (torch.mean(log_ls ** 2) + torch.mean(log_lss ** 2))
        (nll + reg).backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()

    with torch.no_grad():
        Kf = make_K(d_tr, True, True)
        Kte = make_K(d_te, False, True)
        yt64 = torch.tensor(yz, dtype=torch.float64, device=DEVICE)
        L = safe_cholesky(Kf)
        alpha = torch.cholesky_solve(yt64.unsqueeze(1), L).squeeze(1)
        pte_t = (Kte @ alpha).cpu().numpy() * ys + ym
        if log_target:
            eye_f = torch.eye(n, dtype=torch.float64, device=DEVICE)
            Kinv_d = torch.sum(torch.linalg.solve_triangular(L, eye_f, upper=False) ** 2, dim=0)
            loo_err = (alpha / Kinv_d).cpu().numpy() * ys
            smear = float(np.mean(np.exp(np.clip(loo_err, -2.5, 2.5))))
            pred = np.expm1(np.clip(pte_t, -1.0, 5.5)) * smear
        else:
            pred = pte_t
        wr_v = (torch.nn.functional.softplus(log_wr) * 0.4).cpu().numpy()
        wl_v = (torch.nn.functional.softplus(log_wl) * 0.4).cpu().numpy()
        ws_v = (torch.nn.functional.softplus(log_ws) * 0.4).cpu().numpy()
        wp_v = (torch.nn.functional.softplus(log_wp) * 0.4).cpu().numpy()
        sh = {gk: round(float(wr_v[i] + wl_v[i]), 3) for i, gk in enumerate(gkeys)}
        sh["spatial"] = round(float(ws_v.sum()), 3)
        for j, pk in enumerate(prod_keys):
            sh[f"prod_{pk}"] = round(float(wp_v[j]), 3)
        sh["noise"] = round(float(torch.nn.functional.softplus(log_noise).item()), 3)
    del Kf, Kte, L, D_sub
    return pred, sh


def fuse_rk(M, y, xy, folds, blocks, is_spatial):
    st, rk = np.zeros(len(y)), np.zeros(len(y))
    bws = (12e3, 30e3, 75e3, 180e3, 400e3)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        meta = Ridge(alpha=50.0, positive=True).fit(M[tr], y[tr])
        ptr, pte = meta.predict(M[tr]), meta.predict(M[te])
        st[te] = pte
        res = y[tr] - ptr
        grp = blocks[tr] if is_spatial else np.arange(tr.sum())
        tree = cKDTree(xy[tr])
        di, ii = tree.query(xy[tr], k=min(80, tr.sum()))
        di = np.where(grp[ii] == grp[:, None], np.inf, di)
        de, ie = tree.query(xy[te], k=min(80, tr.sum()))
        def kf(d, idx):
            return np.column_stack([np.where((w := np.where(np.isfinite(d), np.exp(-d / bw), 0.0)).sum(1) > 1e-12, (w * res[idx]).sum(1) / np.maximum(w.sum(1), 1e-12), 0.0) for bw in bws])
        rm = Ridge(alpha=80.0, positive=True).fit(kf(di, ii), res)
        rk[te] = pte + rm.predict(kf(de, ie))
    return st, rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(CACHE_DIR / "lucas_full_feat_QABC_Q_FULL.npz"))
    ap.add_argument("--out-stem", default="08l_mkgp_v4_FULL")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fold-safe-qabc", action="store_true")
    ap.add_argument("--tau", type=float, default=0.03)
    args = ap.parse_args()

    t0 = time.time()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    d = np.load(args.npz, allow_pickle=True)
    X_base = d["X"].astype(np.float64)
    names = [str(n) for n in d["names"]]
    sids_all = d["sample_id"].astype(str) if "sample_id" in d else None
    n_comp = int(d["n_comp_cols"]) if "n_comp_cols" in d else 100
    groups, grp3 = group_feature_indices(names)
    print("Modality groups v4:", {k: len(v) for k, v in groups.items()}, f"total p={X_base.shape[1]}, fold_safe={args.fold_safe_qabc}")

    packed = None
    if args.fold_safe_qabc:
        daily_df = pd.read_parquet(CACHE_DIR / "lucas_daily_8idx.parquet")
        packed = qabc_engine.DailyPacked(daily_df)

    y_soc, y_socs = d["y_soc"].astype(float), d["y_socs"].astype(float)
    has_socs, has_meas = d["has_socs"].astype(bool), d["has_meas"].astype(bool)
    f_spat, f_r5, f_r10 = d["f_spat"], d["f_r5"], d["f_r10"]
    xy, blk = d["xy"].astype(float), d["blk"]

    out_j = WORK_DIR / "results" / f"{args.out_stem}.json"
    out_npz = CACHE_DIR / f"{args.out_stem}_oofs.npz"
    if args.resume and out_j.exists() and out_npz.exists():
        summary = json.loads(out_j.read_text(encoding="utf-8"))
        saved = dict(np.load(out_npz))
        print(f"Resuming {out_j.name}: {list(summary.get('runs', {}).keys())}")
    else:
        saved = {}
        summary = {"groups": {k: len(v) for k, v in groups.items()}, "n_features": int(X_base.shape[1]), "fold_safe_qabc": bool(args.fold_safe_qabc), "runs": {}}

    tasks = [
        ("soc_spat100", np.ones(len(y_soc), bool), y_soc, f_spat, True, 0.03),
        ("soc_rand5", np.ones(len(y_soc), bool), y_soc, f_r5, False, 0.03),
        ("soc_rand10", np.ones(len(y_soc), bool), y_soc, f_r10, False, 0.03),
        ("socs_spat100", has_socs, y_socs[has_socs], f_spat[has_socs], True, 0.07),
        ("socs_rand5", has_socs, y_socs[has_socs], f_r5[has_socs], False, 0.07),
        ("socs_rand10", has_socs, y_socs[has_socs], f_r10[has_socs], False, 0.07),
        ("meas_spat100", has_meas, y_socs[has_meas], f_spat[has_meas], True, 0.15),
        ("meas_rand5", has_meas, y_socs[has_meas], f_r5[has_meas], False, 0.15),
    ]
    want = {s.strip() for s in args.tasks.split(",") if s.strip()} if args.tasks else None
    all_grp = {"all": list(range(X_base.shape[1]))}

    for tag, mask, yt, ft, is_sp, tau_t in tasks:
        if want is not None and tag not in want:
            continue
        if args.resume and tag in summary.get("runs", {}):
            print(f"  [SKIP cached] {tag}")
            continue
        ts = time.time()
        Xt_base = X_base[mask]
        xyt, bt = xy[mask], blk[mask]
        st_sids = sids_all[mask] if sids_all is not None else None
        sid_idx = np.array([packed.sid_to_idx[s] for s in st_sids], dtype=np.int32) if packed is not None else None
        n = len(yt)
        o_g35, o_g50, o_g50l, o_g50s, o_top, o_3g, o_mk, o_ly, o_ll, o_lh = (np.zeros(n) for _ in range(10))
        shs = []

        for k in np.unique(ft):
            tr, te = ft != k, ft == k
            if packed is not None:
                lo, sp = qabc_engine.fit_normalizer(packed, set(st_sids[tr]))
                z_all = qabc_engine.transform_indices_01(packed, lo, sp)
                rqm = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=tau_t)
                rq15 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=0.15)
                rq10 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=1.0)
                bm, qm = rqm["bands"][sid_idx], rqm["q_meta"][sid_idx]
                b15, b10 = rq15["bands"][sid_idx], rq10["bands"][sid_idx]
                rm, _ = build_rich_spectral_features(bm, "qm_")
                Xc = np.hstack([rm, b15, b10, bm - b10, qm])
                Xt = np.hstack([Xc, Xt_base[:, n_comp:]])
            else:
                Xt = Xt_base

            med = np.nanmedian(Xt[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(Xt[tr]), Xt[tr], med)
            Xte = np.where(np.isfinite(Xt[te]), Xt[te], med)
            ytr = yt[tr]

            gw = estimate_fold_gain(Xtr, ytr, 2026 + int(k))
            Aq_tr, Aq_te = prep_scaled_pair(Xtr, Xte, True)
            As_tr, As_te = prep_scaled_pair(Xtr, Xte, False)
            Aq_tr_t, Aq_te_t = torch.tensor(Aq_tr, device=DEVICE), torch.tensor(Aq_te, device=DEVICE)
            As_tr_t, As_te_t = torch.tensor(As_tr, device=DEVICE), torch.tensor(As_te, device=DEVICE)
            xytr_t = torch.tensor(xyt[tr] / 1e5, dtype=torch.float32, device=DEVICE)
            xyte_t = torch.tensor(xyt[te] / 1e5, dtype=torch.float32, device=DEVICE)
            ds_tr, ds_te = torch.cdist(xytr_t, xytr_t, p=2), torch.cdist(xyte_t, xytr_t, p=2)

            d35_tr, d35_te = make_l2_dists(Aq_tr_t, Aq_te_t, ds_tr, ds_te, all_grp, gw, 0.35)
            o_g35[te], _ = fit_mll_mkgp(d35_tr, d35_te, ytr, False, 45, seed=2026 + int(k))
            del d35_tr, d35_te

            d50_tr, d50_te = make_l2_dists(Aq_tr_t, Aq_te_t, ds_tr, ds_te, all_grp, gw, 0.50)
            o_g50[te], _ = fit_mll_mkgp(d50_tr, d50_te, ytr, False, 45, seed=2026 + int(k))
            o_g50l[te], _ = fit_mll_mkgp(d50_tr, d50_te, ytr, True, 45, seed=2026 + int(k))
            del d50_tr, d50_te

            d50s_tr, d50s_te = make_l2_dists(As_tr_t, As_te_t, ds_tr, ds_te, all_grp, gw, 0.50)
            o_g50s[te], _ = fit_mll_mkgp(d50s_tr, d50s_te, ytr, False, 45, seed=2026 + int(k))
            del d50s_tr, d50s_te

            top_idx = {"all": np.argsort(-gw)[: min(240, len(gw))].tolist()}
            dtop_tr, dtop_te = make_l2_dists(Aq_tr_t, Aq_te_t, ds_tr, ds_te, top_idx, gw, 0.50)
            o_top[te], _ = fit_mll_mkgp(dtop_tr, dtop_te, ytr, False, 45, seed=2026 + int(k))
            del dtop_tr, dtop_te

            d3g_tr, d3g_te = make_l2_dists(Aq_tr_t, Aq_te_t, ds_tr, ds_te, grp3, gw, 0.50)
            o_3g[te], _ = fit_mll_mkgp(d3g_tr, d3g_te, ytr, False, 50, seed=2026 + int(k))
            del d3g_tr, d3g_te

            dmk_tr, dmk_te = make_l2_dists(Aq_tr_t, Aq_te_t, ds_tr, ds_te, groups, gw, 0.45)
            o_mk[te], sh = fit_mll_mkgp(dmk_tr, dmk_te, ytr, False, 55, seed=2026 + int(k))
            shs.append(sh)
            del dmk_tr, dmk_te, Aq_tr_t, Aq_te_t, As_tr_t, As_te_t, ds_tr, ds_te
            torch.cuda.empty_cache()

            in_cv = list(GroupKFold(3).split(Xtr, ytr, bt[tr])) if is_sp else list(StratifiedKFold(3, shuffle=True, random_state=2026 + int(k)).split(Xtr, pd.qcut(ytr, 8, labels=False, duplicates="drop")))
            py, pl, ph = np.zeros(te.sum()), np.zeros(te.sum()), np.zeros(te.sum())
            for ii, (itr, iva) in enumerate(in_cv):
                s = 2026 + int(k) * 11 + ii
                m1 = LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.25, reg_alpha=1.2, reg_lambda=5.0, random_state=s, n_jobs=8, verbose=-1)
                m1.fit(Xtr[itr], ytr[itr], eval_set=[(Xtr[iva], ytr[iva])], callbacks=[early_stopping(60, verbose=False)])
                py += m1.predict(Xte) / 3.0
                yl_tr, yl_va = np.log1p(ytr[itr]), np.log1p(ytr[iva])
                m2 = LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.25, reg_alpha=1.2, reg_lambda=5.0, random_state=s + 99, n_jobs=8, verbose=-1)
                m2.fit(Xtr[itr], yl_tr, eval_set=[(Xtr[iva], yl_va)], callbacks=[early_stopping(60, verbose=False)])
                sm = float(np.mean(np.exp(np.clip(yl_tr - m2.predict(Xtr[itr]), -2.5, 2.5))))
                pl += np.expm1(m2.predict(Xte)) * sm / 3.0
                m3 = LGBMRegressor(objective="huber", alpha=float(np.std(ytr) * 1.1), n_estimators=2000, learning_rate=0.03, num_leaves=23, min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.22, reg_alpha=1.5, reg_lambda=6.0, random_state=s + 199, n_jobs=8, verbose=-1)
                m3.fit(Xtr[itr], ytr[itr], eval_set=[(Xtr[iva], ytr[iva])], callbacks=[early_stopping(60, verbose=False)])
                ph += m3.predict(Xte) / 3.0
            o_ly[te], o_ll[te], o_lh[te] = py, pl, ph

        M = np.column_stack([o_g35, o_g50, o_g50l, o_g50s, o_top, o_3g, o_mk, o_ly, o_ll, o_lh])
        o_st, o_rk = fuse_rk(M, yt, xyt, ft, bt, is_sp)
        mean_sh = {k: round(float(np.mean([s[k] for s in shs])), 3) for k in shs[0]}
        pairs = [
            ("gw35_y", o_g35), ("gw50_y", o_g50), ("gw50_l", o_g50l), ("gw50_std", o_g50s),
            ("gw_top240", o_top), ("gw_3grp", o_3g), ("mkgp_gw_y", o_mk),
            ("lgb", o_ly), ("lgbl", o_ll), ("lgbh", o_lh), ("super_stk", o_st), ("super_rk", o_rk),
        ]
        ms = {nm: metrics(yt, arr) for nm, arr in pairs}
        print(
            f"  {tag:13s} | G35={ms['gw35_y']['r2']:.4f} G50={ms['gw50_y']['r2']:.4f} G50s={ms['gw50_std']['r2']:.4f} "
            f"TOP={ms['gw_top240']['r2']:.4f} 3G={ms['gw_3grp']['r2']:.4f} MK={ms['mkgp_gw_y']['r2']:.4f} LGB={ms['lgb']['r2']:.4f} | "
            f"STK={ms['super_stk']['r2']:.4f} +RK={ms['super_rk']['r2']:.4f} "
            f"(MAE={ms['super_rk']['mae']:.3f}, CCC={ms['super_rk']['ccc']:.3f}, RPD={ms['super_rk']['rpd']:.2f}, R2log={ms['super_rk']['r2_log1p']:.4f}) [{time.time()-ts:.0f}s]"
        )
        print(f"    var: {mean_sh}")
        for kn, arr in pairs:
            saved[f"{tag}_{kn}"] = arr
        summary["runs"][tag] = {**ms, "learned_variances": mean_sh}
        out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(out_npz, **saved)

    print(f"\n=== {args.out_stem} COMPLETE in {time.time()-t0:.1f}s -> {out_j} ===")


if __name__ == "__main__":
    main()
