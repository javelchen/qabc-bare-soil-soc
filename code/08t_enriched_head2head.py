#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08t_enriched_head2head.py
Fast, 100% strictly leak-free head-to-head comparison of QABC+Q vs HF_primary vs C0_Clear
on the IDENTICAL 806-843 feature enriched multi-source EO + SCORPAN stack (RTX 4090).
Runs GW50_GP + GW50_GP_log1p + LGBM + SuperStack on HF_primary_FULL & C0_Clear_FULL
for soc_spat100, soc_rand5, socs_spat100, socs_rand5, then computes 2,000-resample
spatial-block paired BCa 95% CIs vs 08l_mkgp_v4_FULL (QABC+Q)!
Run with: python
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
import torch
from lightgbm import LGBMRegressor, early_stopping
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "code"))
import metrics_lib

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    t0 = time.time()
    sp = importlib.util.spec_from_file_location("m08l", str(WORK_DIR / "code" / "08l_mkgp_v4_4090.py"))
    m08l = importlib.util.module_from_spec(sp); sp.loader.exec_module(m08l)

    o_q = np.load(CACHE_DIR / "08l_mkgp_v4_FULL_oofs.npz")
    dq = np.load(CACHE_DIR / "lucas_full_feat_QABC_Q_FULL.npz", allow_pickle=True)
    y_soc, y_socs = dq["y_soc"].astype(float), dq["y_socs"].astype(float)
    has_socs = dq["has_socs"].astype(bool)
    f_spat, f_r5, xy, blk = dq["f_spat"], dq["f_r5"], dq["xy"].astype(float), dq["blk"]

    res = {}
    oofs = {}
    tasks = [
        ("soc_spat100", np.ones(len(y_soc), bool), y_soc, f_spat, True),
        ("soc_rand5", np.ones(len(y_soc), bool), y_soc, f_r5, False),
        ("socs_spat100", has_socs, y_socs[has_socs], f_spat[has_socs], True),
        ("socs_rand5", has_socs, y_socs[has_socs], f_r5[has_socs], False),
    ]

    for cm in ("HF_primary", "C0_Clear"):
        dc = np.load(CACHE_DIR / f"lucas_full_feat_{cm}_FULL.npz", allow_pickle=True)
        Xc = dc["X"].astype(np.float64)
        all_grp = {"all": list(range(Xc.shape[1]))}
        res[cm] = {}
        for tag, mask, yt, ft, is_sp in tasks:
            ts = time.time()
            Xt, xyt, bt = Xc[mask], xy[mask], blk[mask]
            n = len(yt)
            o_g50, o_g50l, o_ly, o_ll = (np.zeros(n) for _ in range(4))
            for k in np.unique(ft):
                tr, te = ft != k, ft == k
                med = np.nanmedian(Xt[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
                Xtr = np.where(np.isfinite(Xt[tr]), Xt[tr], med)
                Xte = np.where(np.isfinite(Xt[te]), Xt[te], med)
                ytr = yt[tr]
                gw = m08l.estimate_fold_gain(Xtr, ytr, 2026 + int(k))
                Aq_tr, Aq_te = m08l.prep_scaled_pair(Xtr, Xte, True)
                Aq_tr_t, Aq_te_t = torch.tensor(Aq_tr, device=DEVICE), torch.tensor(Aq_te, device=DEVICE)
                xytr_t = torch.tensor(xyt[tr] / 1e5, dtype=torch.float32, device=DEVICE)
                xyte_t = torch.tensor(xyt[te] / 1e5, dtype=torch.float32, device=DEVICE)
                ds_tr, ds_te = torch.cdist(xytr_t, xytr_t, p=2), torch.cdist(xyte_t, xytr_t, p=2)
                d50_tr, d50_te = m08l.make_l2_dists(Aq_tr_t, Aq_te_t, ds_tr, ds_te, all_grp, gw, 0.50)
                o_g50[te], _ = m08l.fit_mll_mkgp(d50_tr, d50_te, ytr, False, 45, seed=2026 + int(k))
                o_g50l[te], _ = m08l.fit_mll_mkgp(d50_tr, d50_te, ytr, True, 45, seed=2026 + int(k))
                del d50_tr, d50_te, Aq_tr_t, Aq_te_t, ds_tr, ds_te
                torch.cuda.empty_cache()

                in_cv = list(GroupKFold(3).split(Xtr, ytr, bt[tr])) if is_sp else list(StratifiedKFold(3, shuffle=True, random_state=2026 + int(k)).split(Xtr, pd.qcut(ytr, 8, labels=False, duplicates="drop")))
                py, pl = np.zeros(te.sum()), np.zeros(te.sum())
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
                o_ly[te], o_ll[te] = py, pl

            o_st, _ = m08l.fuse_rk(np.column_stack([o_g50, o_g50l, o_ly, o_ll]), yt, xyt, ft, bt, is_sp)
            # Paired comparison vs QABC+Q identical 4-model subset (gw50_y, gw50_l, lgb, lgbl)!
            q_st, _ = m08l.fuse_rk(np.column_stack([o_q[f"{tag}_gw50_y"], o_q[f"{tag}_gw50_l"], o_q[f"{tag}_lgb"], o_q[f"{tag}_lgbl"]]), yt, xyt, ft, bt, is_sp)
            bs_mae = metrics_lib.spatial_block_paired_bootstrap(yt, q_st, o_st, bt, "mae", 2000, seed=202603)
            bs_r2 = metrics_lib.spatial_block_paired_bootstrap(yt, q_st, o_st, bt, "r2", 2000, seed=202604)
            mc, mq = m08l.metrics(yt, o_st), m08l.metrics(yt, q_st)
            res[cm][tag] = {"comp_4m": mc, "qabc_4m": mq, "delta_QABC_minus_comp_mae": bs_mae, "delta_QABC_minus_comp_r2": bs_r2}
            oofs[f"{cm}_{tag}_st"] = o_st
            oofs[f"QABC4m_{tag}_st"] = q_st
            print(f"  {cm:11s} [{tag:12s}] | Comp R2={mc['r2']:.4f} MAE={mc['mae']:.3f} vs QABC+Q R2={mq['r2']:.4f} MAE={mq['mae']:.3f} | dMAE={bs_mae['delta']:+.4f} [{bs_mae['ci_low']:+.4f},{bs_mae['ci_high']:+.4f}] dR2={bs_r2['delta']:+.4f} [{time.time()-ts:.0f}s]")

    out_j = WORK_DIR / "results" / "08t_enriched_head2head.json"
    out_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(CACHE_DIR / "08t_h2h_oofs.npz", **oofs)
    print(f"=== 08t HEAD-TO-HEAD COMPLETE in {time.time()-t0:.1f}s -> {out_j} ===")


if __name__ == "__main__":
    main()
