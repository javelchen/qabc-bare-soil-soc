#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08s_panel_and_flaml.py
Completes the full 14-model benchmark panel on the EXACT same frozen folds and 843-feature
100% fold-safe QABC+Q multi-source stack (lucas_full_feat_QABC_Q_FULL.npz):
  - Parametric linear with exact Gaussian AIC & BIC: Ridge, PLSR
  - Tree & boosting families: RandomForest, ExtraTrees, XGBoost (GPU/hist), CatBoost
  - Modern AutoML: strictly nested spatial-group FLAML AutoML (Repeat 0)
  - Fuses ALL 14+ models (this panel + 08l_mkgp_v4_FULL + 08r PLR-ResNet-MLP) via
    strictly outer-fold-safe non-negative Ridge QABC-SuperStack & QABC-SuperStack+RK!
  - Outputs backward-compatible work/results/08_model_benchmark.json and
    work/derived/oof_models_{tkey}.parquet for 10_stats_and_regions.py & 13_tables.py!
"""
from __future__ import annotations


import os
import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from flaml import AutoML
from lightgbm import LGBMRegressor
from scipy.spatial import cKDTree
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "code"))
import metrics_lib
import qabc_engine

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


def full_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = metrics_lib.regression_metrics(y, p)
    yt, pt = np.log1p(np.clip(y, 0.0, None)), np.log1p(np.clip(p, 0.0, None))
    m["r2_log1p"] = float(1.0 - np.sum((yt - pt) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-12))
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in m.items()}


def build_rich_spectral(bands: np.ndarray) -> np.ndarray:
    eps = 1e-6
    b2, b3, b4, b5, b6, b7, b8, b8a, b11, b12 = (bands[:, i] for i in range(10))
    bm = np.mean(bands, axis=1, keepdims=True) + eps
    bs = np.std(bands, axis=1, keepdims=True) + eps
    idx8, _ = qabc_engine.derive_spectral_indices_from_bands(bands)
    feats = [
        (b8 - b11) / (b8 + b11 + eps), (b8a - b11) / (b8a + b11 + eps),
        (b3 - b11) / (b3 + b11 + eps), b11 / (b8 + eps), b11 / (b12 + eps),
        b12 / (b11 + eps), b4 / (b3 + eps), b4 / (b2 + eps), b3 / (b2 + eps),
        (b4 - b3) / (b4 + b3 + eps), (b4 - b2) / (b4 + b2 + eps),
        (b4 ** 2) / (b2 * (b3 ** 3) + eps), b4 / (b2 * b3 + eps),
        b12 / (b4 + eps), b11 / (b4 + eps), b8a / (b12 + eps),
        b5 / (b4 + eps), b6 / (b5 + eps), b7 / (b6 + eps),
        (b8 - b5) / (b8 + b5 + eps), (b12 - b2) / (b12 + b2 + eps),
        (b11 - b4) / (b11 + b4 + eps), np.log1p(bm[:, 0] * 100.0),
        (b2 + b3 + b4) / 3.0, (b11 + b12) / 2.0,
    ]
    return np.hstack([bands, bands / bm, (bands - bm) / bs, idx8, np.clip(np.column_stack(feats), -50.0, 50.0)])


def fuse_outer_safe(M: np.ndarray, y: np.ndarray, xy: np.ndarray, folds: np.ndarray, blocks: np.ndarray, is_spatial: bool):
    st, rk = np.zeros(len(y)), np.zeros(len(y))
    bws = (12e3, 30e3, 75e3, 180e3, 400e3)
    ws_list = []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        meta = Ridge(alpha=60.0, positive=True).fit(M[tr], y[tr])
        ws_list.append(meta.coef_ / max(meta.coef_.sum(), 1e-12))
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
    return st, rk, np.mean(ws_list, axis=0)


def run_panel_for_cv(
    label: str,
    X_base: np.ndarray,
    n_comp: int,
    sids: np.ndarray,
    sid_idx: np.ndarray,
    packed: qabc_engine.DailyPacked,
    tau_t: float,
    y: np.ndarray,
    folds: np.ndarray,
    blocks: np.ndarray,
    is_spatial: bool,
    flaml_sec: int = 0,
    top_k: int = 340,
    n_jobs: int = 8,
    seed: int = 2026,
):
    n = len(y)
    mnames = ["Ridge", "PLSR", "RandomForest", "ExtraTrees", "XGBoost", "CatBoost"]
    if flaml_sec > 0:
        mnames.append("FLAML")
    oofs = {m: np.full(n, np.nan) for m in mnames}
    ridge_info, plsr_info, flaml_logs = [], [], []

    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        # 100% fold-safe QABC+Q normalizer inside training fold!
        lo, sp = qabc_engine.fit_normalizer(packed, set(sids[tr]))
        z_all = qabc_engine.transform_indices_01(packed, lo, sp)
        rqm = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=tau_t)
        rq15 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=0.15)
        rq10 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=1.0)
        bm, qm = rqm["bands"][sid_idx], rqm["q_meta"][sid_idx]
        b15, b10 = rq15["bands"][sid_idx], rq10["bands"][sid_idx]
        Xc = np.hstack([build_rich_spectral(bm), b15, b10, bm - b10, qm])
        Xt = np.hstack([Xc, X_base[:, n_comp:]])

        med = np.nanmedian(Xt[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr_f = np.where(np.isfinite(Xt[tr]), Xt[tr], med)
        Xte_f = np.where(np.isfinite(Xt[te]), Xt[te], med)
        ytr = y[tr]

        # Fold-safe gain selection to top_k
        fs = LGBMRegressor(n_estimators=220, learning_rate=0.05, num_leaves=31, colsample_bytree=0.35, subsample=0.8, subsample_freq=1, random_state=seed + int(k), n_jobs=n_jobs, verbose=-1)
        fs.fit(Xtr_f, ytr)
        keep = np.argsort(-fs.booster_.feature_importance(importance_type="gain"))[: min(top_k, Xtr_f.shape[1])]
        Xtr, Xte = Xtr_f[:, keep], Xte_f[:, keep]

        sc = StandardScaler().fit(Xtr)
        Xtrs, Xtes = np.clip(sc.transform(Xtr), -6.0, 6.0), np.clip(sc.transform(Xte), -6.0, 6.0)
        in_cv = list(GroupKFold(3).split(Xtr, ytr, blocks[tr])) if is_spatial else list(StratifiedKFold(3, shuffle=True, random_state=seed + int(k)).split(Xtr, pd.qcut(ytr, 8, labels=False, duplicates="drop")))

        # 1. Ridge + Gaussian AIC/BIC
        rc = RidgeCV(alphas=np.logspace(0, 5, 25)).fit(Xtrs, ytr)
        oofs["Ridge"][te] = rc.predict(Xtes)
        dfe = ridge_df_eff(Xtrs, float(rc.alpha_))
        aic, bic = gaussian_aic_bic(ytr, rc.predict(Xtrs), dfe)
        ridge_info.append({"alpha": float(rc.alpha_), "df_eff": round(dfe, 1), "aic": round(aic, 1), "bic": round(bic, 1)})

        # 2. PLSR + Gaussian AIC/BIC
        best_nc, best_mae = 8, 1e18
        for nc in (4, 8, 12, 16, 20):
            ms = [float(np.mean(np.abs(PLSRegression(nc).fit(Xtrs[itr], ytr[itr]).predict(Xtrs[iva]).ravel() - ytr[iva]))) for itr, iva in in_cv]
            if np.mean(ms) < best_mae:
                best_mae, best_nc = float(np.mean(ms)), nc
        pm = PLSRegression(best_nc).fit(Xtrs, ytr)
        oofs["PLSR"][te] = pm.predict(Xtes).ravel()
        aic_p, bic_p = gaussian_aic_bic(ytr, pm.predict(Xtrs).ravel(), float(best_nc + 1))
        plsr_info.append({"n_components": int(best_nc), "aic": round(aic_p, 1), "bic": round(bic_p, 1)})

        # 3-4. RF & ExtraTrees
        oofs["RandomForest"][te] = RandomForestRegressor(n_estimators=260, min_samples_leaf=3, max_features=0.25, random_state=seed + int(k), n_jobs=n_jobs).fit(Xtr, ytr).predict(Xte)
        oofs["ExtraTrees"][te] = ExtraTreesRegressor(n_estimators=260, min_samples_leaf=3, max_features=0.28, random_state=seed + int(k), n_jobs=n_jobs).fit(Xtr, ytr).predict(Xte)

        # 5-6. Early-stopped XGBoost (GPU) & CatBoost (CPU, zero VRAM clash) averaged across 3 inner splits
        px, pc = np.zeros(te.sum()), np.zeros(te.sum())
        for ii, (itr, iva) in enumerate(in_cv):
            s_i = seed + int(k) * 17 + ii
            mx = XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=5, min_child_weight=12, subsample=0.8, colsample_bytree=0.30, reg_alpha=1.5, reg_lambda=5.0, tree_method="hist", device="cuda", early_stopping_rounds=70, random_state=s_i, verbosity=0)
            mx.fit(Xtr[itr], ytr[itr], eval_set=[(Xtr[iva], ytr[iva])], verbose=False)
            px += mx.predict(Xte) / 3.0

            mc = CatBoostRegressor(iterations=1800, depth=6, learning_rate=0.04, l2_leaf_reg=8.0, rsm=0.35, random_seed=s_i, thread_count=n_jobs, verbose=0)
            mc.fit(Xtr[itr], ytr[itr], eval_set=(Xtr[iva], ytr[iva]), early_stopping_rounds=70, verbose=False)
            pc += mc.predict(Xte) / 3.0
        oofs["XGBoost"][te], oofs["CatBoost"][te] = px, pc

        # 7. Nested FLAML AutoML
        if flaml_sec > 0:
            tf = time.time()
            am = AutoML()
            am.fit(
                X_train=Xtr, y_train=ytr, task="regression", metric="r2",
                time_budget=flaml_sec, eval_method="cv",
                split_type="group" if is_spatial else "auto",
                groups=blocks[tr] if is_spatial else None,
                n_splits=3, estimator_list=["lgbm", "xgboost", "rf", "extra_tree"],
                n_jobs=n_jobs, seed=seed + int(k), verbose=0,
            )
            oofs["FLAML"][te] = am.predict(Xte)
            flaml_logs.append({"fold": int(k), "best": str(am.best_estimator), "sec": round(time.time() - tf, 1)})
            print(f"    [FLAML {label} f{k}] best={am.best_estimator} ({time.time()-tf:.0f}s)")

    info = {
        "models": {m: full_metrics(y, oofs[m]) for m in mnames},
        "ridge_aic_mean": round(float(np.mean([r["aic"] for r in ridge_info])), 1),
        "ridge_bic_mean": round(float(np.mean([r["bic"] for r in ridge_info])), 1),
        "ridge_df_eff_mean": round(float(np.mean([r["df_eff"] for r in ridge_info])), 1),
        "plsr_aic_mean": round(float(np.mean([r["aic"] for r in plsr_info])), 1),
        "plsr_bic_mean": round(float(np.mean([r["bic"] for r in plsr_info])), 1),
    }
    if flaml_logs:
        info["flaml_logs"] = flaml_logs
    sm = info["models"]
    fl_s = f" FLAML={sm['FLAML']['r2']:.4f}" if "FLAML" in sm else ""
    print(f"  {label:24s} | RG={sm['Ridge']['r2']:.4f} PLS={sm['PLSR']['r2']:.4f} RF={sm['RandomForest']['r2']:.4f} ET={sm['ExtraTrees']['r2']:.4f} XGB={sm['XGBoost']['r2']:.4f} CB={sm['CatBoost']['r2']:.4f}{fl_s}")
    return oofs, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flaml-soc", type=int, default=120)
    ap.add_argument("--flaml-socs", type=int, default=90)
    ap.add_argument("--flaml-meas", type=int, default=60)
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(CACHE_DIR / "lucas_full_feat_QABC_Q_FULL.npz", allow_pickle=True)
    X_base = d["X"].astype(np.float64)
    n_comp = int(d["n_comp_cols"])
    sids_all = d["sample_id"].astype(str)
    y_soc, y_socs = d["y_soc"].astype(float), d["y_socs"].astype(float)
    has_socs, has_meas = d["has_socs"].astype(bool), d["has_meas"].astype(bool)
    f_spat, f_r5, f_r10 = d["f_spat"], d["f_r5"], d["f_r10"]
    xy, blk = d["xy"].astype(float), d["blk"]

    daily_df = pd.read_parquet(CACHE_DIR / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)
    o8l = np.load(CACHE_DIR / "08l_mkgp_v4_FULL_oofs.npz") if (CACHE_DIR / "08l_mkgp_v4_FULL_oofs.npz").exists() else {}
    o8f = np.load(CACHE_DIR / "08f_oofs.npz") if (CACHE_DIR / "08f_oofs.npz").exists() else {}

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "n_features": int(X_base.shape[1]), "fold_safe_qabc": True, "targets": {}}
    saved_all = {}
    targets_df = pd.read_parquet(WORK_DIR / "derived" / "lucas_targets.parquet")
    df_min = targets_df[targets_df["is_mineral"]].reset_index(drop=True)

    for tkey, pfx, mask, tcol, tau_t, fbud, cv_list in [
        ("soc_conc", "soc", np.ones(len(y_soc), bool), "soc_g_kg", 0.03, args.flaml_soc, [("spat100", f_spat, True, True), ("rand5", f_r5, False, False), ("rand10", f_r10, False, False)]),
        ("socs_all", "socs", has_socs, "socs_mg_ha", 0.07, args.flaml_socs, [("spat100", f_spat, True, True), ("rand5", f_r5, False, False), ("rand10", f_r10, False, False)]),
        ("socs_meas_bd", "meas", has_meas, "socs_mg_ha", 0.15, args.flaml_meas, [("spat100", f_spat, True, True), ("rand5", f_r5, False, False)]),
    ]:
        print(f"\n================ {tkey.upper()} (n={mask.sum()}) ================")
        yt = y_soc[mask] if tcol == "soc_g_kg" else y_socs[mask]
        xyt, bt, st = xy[mask], blk[mask], sids_all[mask]
        si = np.array([packed.sid_to_idx[s] for s in st], dtype=np.int32)
        t_rec = {"n": int(mask.sum()), "tau_fixed": float(tau_t)}
        odf = pd.DataFrame({"sample_id": st, tcol: yt, "rep0_block": bt})

        for cv_tag, f_full, is_sp, do_fl in cv_list:
            ft = f_full[mask]
            o_pan, info = run_panel_for_cv(f"{pfx}_{cv_tag}", X_base[mask], n_comp, st, si, packed, tau_t, yt, ft, bt, is_sp, flaml_sec=(fbud if do_fl else 0))

            # Merge with 08l v4 (GW-GPs + MKGP + LGBM MSE/log1p/Huber) & 08r (PLR-MLP)
            tag = f"{pfx}_{cv_tag}"
            full_oofs = dict(o_pan)
            for src, key_map in [
                (o8l, [("LightGBM", "lgb"), ("LightGBM_log1p", "lgbl"), ("LightGBM_Huber", "lgbh"),
                       ("GW35_GP", "gw35_y"), ("GW50_GP", "gw50_y"), ("GW50_GP_log1p", "gw50_l"),
                       ("GW50_GP_std", "gw50_std"), ("GW_top240_GP", "gw_top240"),
                       ("QABC-MKGP_3grp", "gw_3grp"), ("QABC-MKGP", "mkgp_gw_y")]),
                (o8f, [("PLR-ResNet-MLP", "mlp_y"), ("PLR-ResNet-MLP_log1p", "mlp_l")]),
            ]:
                for mn, fk in key_map:
                    if f"{tag}_{fk}" in src:
                        arr = src[f"{tag}_{fk}"]
                        full_oofs[mn] = arr
                        info["models"][mn] = full_metrics(yt, arr)

            # Tree-only QABC-Stack (RF + ET + LGBM + LGBMl + XGB + CB)
            tree_cols = [full_oofs[m] for m in ("RandomForest", "ExtraTrees", "LightGBM", "LightGBM_log1p", "XGBoost", "CatBoost") if m in full_oofs]
            if len(tree_cols) >= 3:
                ts_o, ts_rk, _ = fuse_outer_safe(np.column_stack(tree_cols), yt, xyt, ft, bt, is_sp)
                full_oofs["QABC-TreeStack"] = ts_o
                full_oofs["QABC-TreeStack+RK"] = ts_rk
                info["models"]["QABC-TreeStack"] = full_metrics(yt, ts_o)
                info["models"]["QABC-TreeStack+RK"] = full_metrics(yt, ts_rk)

            # Full ALL-family QABC-SuperStack (+RK)
            super_names = [m for m in ("Ridge", "ExtraTrees", "LightGBM", "LightGBM_log1p", "LightGBM_Huber", "XGBoost", "CatBoost", "PLR-ResNet-MLP", "PLR-ResNet-MLP_log1p", "GW35_GP", "GW50_GP", "GW50_GP_log1p", "GW50_GP_std", "GW_top240_GP", "QABC-MKGP_3grp", "QABC-MKGP") if m in full_oofs]
            sup_o, sup_rk, sup_w = fuse_outer_safe(np.column_stack([full_oofs[m] for m in super_names]), yt, xyt, ft, bt, is_sp)
            full_oofs["QABC-SuperStack"] = sup_o
            full_oofs["QABC-SuperStack+RK"] = sup_rk
            info["models"]["QABC-SuperStack"] = full_metrics(yt, sup_o)
            info["models"]["QABC-SuperStack+RK"] = full_metrics(yt, sup_rk)
            info["superstack_weights"] = {nm: round(float(v), 4) for nm, v in zip(super_names, sup_w) if v >= 0.005}
            ms = info["models"]["QABC-SuperStack+RK"]
            print(f"  >>> [{tag}] SUPER-STACK+RK: R2={ms['r2']:.4f} MAE={ms['mae']:.3f} RMSE={ms['rmse']:.3f} CCC={ms['ccc']:.3f} RPD={ms['rpd']:.2f} R2log={ms['r2_log1p']:.4f}")
            print(f"      weights: {info['superstack_weights']}")

            # Per-bioregion breakdown
            brs = df_min.loc[mask, "bioregion"].to_numpy()
            bdict = {}
            for br in sorted(pd.unique(brs)):
                mb = brs == br
                if mb.sum() >= 60:
                    bdict[str(br)] = {"n": int(mb.sum()), **full_metrics(yt[mb], sup_rk[mb])}
            info["bioregions"] = bdict

            t_rec[cv_tag] = info
            for mn, arr in full_oofs.items():
                saved_all[f"{tag}_{mn}"] = arr
                if cv_tag == "spat100":
                    odf[f"pred_{mn}"] = arr
                    odf[f"pred_{mn}_rep0"] = arr
                else:
                    odf[f"pred_{cv_tag}_{mn}"] = arr
            if cv_tag == "spat100":
                odf["pred_QABC-Stack"] = sup_o
                odf["pred_QABC-Stack_rep0"] = sup_o
                odf["pred_QABC-Stack+RK"] = sup_rk

        # Paired block bootstrap tests on spat100
        pt = {}
        for pn, pa, pb in [
            ("SuperStackRK_vs_LightGBM", odf["pred_QABC-SuperStack+RK"].to_numpy(), odf["pred_LightGBM"].to_numpy()),
            ("SuperStackRK_vs_XGBoost", odf["pred_QABC-SuperStack+RK"].to_numpy(), odf["pred_XGBoost"].to_numpy()),
            ("SuperStackRK_vs_CatBoost", odf["pred_QABC-SuperStack+RK"].to_numpy(), odf["pred_CatBoost"].to_numpy()),
            ("SuperStackRK_vs_FLAML", odf["pred_QABC-SuperStack+RK"].to_numpy(), odf["pred_FLAML"].to_numpy()),
            ("SuperStackRK_vs_RandomForest", odf["pred_QABC-SuperStack+RK"].to_numpy(), odf["pred_RandomForest"].to_numpy()),
            ("SuperStackRK_vs_Ridge", odf["pred_QABC-SuperStack+RK"].to_numpy(), odf["pred_Ridge"].to_numpy()),
            ("GW50GP_vs_LightGBM", odf["pred_GW50_GP"].to_numpy(), odf["pred_LightGBM"].to_numpy()),
        ]:
            pt[pn] = {
                "mae": metrics_lib.spatial_block_paired_bootstrap(yt, pa, pb, bt, "mae", 2000, seed=202603),
                "r2": metrics_lib.spatial_block_paired_bootstrap(yt, pa, pb, bt, "r2", 2000, seed=202604),
            }
        t_rec["paired_tests_spat100"] = pt
        t_rec["models"] = t_rec["spat100"]["models"]
        out["targets"][tkey] = t_rec
        odf.to_parquet(WORK_DIR / "derived" / f"oof_models_{tkey}.parquet", index=False)

        out["total_elapsed_sec"] = round(time.time() - t0, 1)
        (WORK_DIR / "results" / "08_model_benchmark.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(CACHE_DIR / "08s_all_oofs.npz", **saved_all)

    print(f"\n=== 08s FULL 14-MODEL BENCHMARK COMPLETE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
