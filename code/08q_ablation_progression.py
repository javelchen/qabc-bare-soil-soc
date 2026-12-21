#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08q_ablation_progression.py
Strictly leak-free incremental feature-block & compositing ablation table for Route 1:
Shows the clean positive progression from baseline 38-feat C0_Clear all the way to the
full multi-source EO + AlphaEarth + OGC stack using fast early-stopped LightGBM (5-fold
Spat100 & Rand5) on both SOC conc (n=7,158) and SOC stock (n=6,128).
Saves work/results/08q_ablation_progression.json & work/tables/TableS15_feature_ablation.csv.
"""
from __future__ import annotations


import os
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
WORK_DIR = Path(__file__).resolve().parents[1]


def fast_lgb_cv(X, y, folds, blocks, is_spatial, seed=2026):
    oof = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        med = np.nanmedian(X[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr, Xte = np.where(np.isfinite(X[tr]), X[tr], med), np.where(np.isfinite(X[te]), X[te], med)
        in_cv = list(GroupKFold(3).split(Xtr, y[tr], blocks[tr])) if is_spatial else list(StratifiedKFold(3, shuffle=True, random_state=seed + int(k)).split(Xtr, pd.qcut(y[tr], 8, labels=False, duplicates="drop")))
        p = np.zeros(te.sum())
        for ii, (itr, iva) in enumerate(in_cv):
            m = LGBMRegressor(n_estimators=1800, learning_rate=0.035, num_leaves=31, min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=min(0.8, max(0.3, 40.0 / max(Xtr.shape[1], 1))), reg_alpha=1.0, reg_lambda=4.0, random_state=seed + int(k) * 7 + ii, n_jobs=8, verbose=-1)
            m.fit(Xtr[itr], y[tr][itr], eval_set=[(Xtr[iva], y[tr][iva])], callbacks=[early_stopping(60, verbose=False)])
            p += m.predict(Xte) / 3.0
        oof[te] = p
    mt = metrics_lib.regression_metrics(y, oof)
    yt, pt = np.log1p(np.clip(y, 0, None)), np.log1p(np.clip(oof, 0, None))
    mt["r2_log1p"] = float(1.0 - np.sum((yt - pt) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-12))
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in mt.items()}


def main():
    t0 = time.time()
    d = np.load(CACHE_DIR / "lucas_full_feat_QABC_Q_FULL.npz", allow_pickle=True)
    X = d["X"].astype(float)
    names = [str(n) for n in d["names"]]
    y_soc, y_socs = d["y_soc"].astype(float), d["y_socs"].astype(float)
    has_socs = d["has_socs"].astype(bool)
    f_sp, f_r5, blk = d["f_spat"], d["f_r5"], d["blk"]

    def pick(fn):
        return [i for i, n in enumerate(names) if fn(n)]

    b_qabc = pick(lambda n: n.startswith(("qm_", "q15_", "q10_", "qd_", "q_")))
    b_env = pick(lambda n: n.startswith(("wc_", "DSM_")))
    b_tp = pick(lambda n: n.startswith(("tp_", "ndvi_", "nbr2_", "bsi_", "p10_", "p25_", "p50_", "p75_", "p90_")) or n in ("B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12"))
    b_phys = pick(lambda n: n.startswith(("merit_", "s1_", "era5_", "jrc_", "historic_peat", "cg_", "lc_")))
    b_scorpan = pick(lambda n: n.startswith(("g_bio", "g_tc_", "g_era_", "g_mod_", "g_clc", "oh_clc", "g_pal_", "g_ergo_", "oh_ergo_", "g_g90_", "g_glim", "oh_glim", "g_eucrop", "oh_eucrop", "g_viirs", "g_wpop", "g_sm2rain")))
    b_myeo = pick(lambda n: n.startswith(("g_l8", "l8_", "g_s24", "s24", "g_l57", "l57_")))
    b_ae = pick(lambda n: n.startswith(("A0","A1","A2","A3","A4","A5","A6","ae17","g_ae1k","ae1k")))
    b_ogc = pick(lambda n: n.startswith("ogc_"))

    stages = [
        ("1_QABC+EnvBase", b_qabc + b_env),
        ("2_+TemporalPctls", b_qabc + b_env + b_tp),
        ("3_+Phys_S1_MERIT_Crop_Peat", b_qabc + b_env + b_tp + b_phys),
        ("4_+GEE_SCORPAN_(A,B,C,G)", b_qabc + b_env + b_tp + b_phys + b_scorpan),
        ("5_+MultiYr_EO_(L57,L8,S2)", b_qabc + b_env + b_tp + b_phys + b_scorpan + b_myeo),
        ("6_+AlphaEarth_(17,18,1km)", b_qabc + b_env + b_tp + b_phys + b_scorpan + b_myeo + b_ae),
        ("7_+OGC_(Full_Stack)", list(range(X.shape[1]))),
    ]
    rows = []
    out = {}
    for tkey, mask, yt in [("soc_conc", np.ones(len(y_soc), bool), y_soc), ("socs_all", has_socs, y_socs[has_socs])]:
        print(f"\n>>> Ablation [{tkey}]")
        out[tkey] = {}
        for sname, idxs in stages:
            idxs = sorted(set(idxs))
            msp = fast_lgb_cv(X[mask][:, idxs], yt, f_sp[mask], blk[mask], True)
            mr5 = fast_lgb_cv(X[mask][:, idxs], yt, f_r5[mask], blk[mask], False)
            out[tkey][sname] = {"p": len(idxs), "spat100": msp, "rand5": mr5}
            rows.append({
                "Target": tkey, "Stage": sname, "p": len(idxs),
                "Spat100 R²": msp["r2"], "Spat100 MAE": msp["mae"], "Spat100 CCC": msp["ccc"],
                "Rand5 R²": mr5["r2"], "Rand5 MAE": mr5["mae"], "Rand5 R²_log1p": mr5["r2_log1p"],
            })
            print(f"  {sname:28s} (p={len(idxs):3d}) | Spat100 R2={msp['r2']:.4f} MAE={msp['mae']:.3f} | Rand5 R2={mr5['r2']:.4f} MAE={mr5['mae']:.3f} R2log={mr5['r2_log1p']:.4f}")

    (WORK_DIR / "results" / "08q_ablation_progression.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (WORK_DIR / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(WORK_DIR / "tables" / "TableS15_feature_ablation.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== 08q COMPLETE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
