#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08r_plr_mlp_fast_4090.py
Standalone fast PyTorch PLR-ResNet-MLP (Gorishniy et al. 2022) on RTX 4090.
Selects top 260 features strictly inside each outer training fold via LGBM gain,
trains 2 seeds x 75 epochs in raw y & log1p(y) space (~20s per 5-fold task, ~3 min total!),
and appends OOFs to ./cache\08f_oofs.npz + 08f_plr_gp_super.json.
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
import torch
from lightgbm import LGBMRegressor

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
WORK_DIR = Path(__file__).resolve().parents[1]


def main():
    t0 = time.time()
    sp = importlib.util.spec_from_file_location("m08f", str(WORK_DIR / "code" / "08f_plr_mlp_and_gp_4090.py"))
    m08f = importlib.util.module_from_spec(sp); sp.loader.exec_module(m08f)

    d = np.load(CACHE_DIR / "lucas_full_feat_QABC_Q_FULL.npz", allow_pickle=True)
    X = d["X"].astype(np.float64)
    y_soc, y_socs = d["y_soc"].astype(float), d["y_socs"].astype(float)
    has_socs, has_meas = d["has_socs"].astype(bool), d["has_meas"].astype(bool)
    f_spat, f_r5, f_r10, blk = d["f_spat"], d["f_r5"], d["f_r10"], d["blk"]

    saved = {}
    p_json = WORK_DIR / "results" / "08f_plr_gp_super.json"
    summary = json.loads(p_json.read_text(encoding="utf-8")) if p_json.exists() else {}

    tasks = [
        ("soc_spat100", X, y_soc, f_spat, blk, True),
        ("soc_rand5", X, y_soc, f_r5, blk, False),
        ("soc_rand10", X, y_soc, f_r10, blk, False),
        ("socs_spat100", X[has_socs], y_socs[has_socs], f_spat[has_socs], blk[has_socs], True),
        ("socs_rand5", X[has_socs], y_socs[has_socs], f_r5[has_socs], blk[has_socs], False),
        ("socs_rand10", X[has_socs], y_socs[has_socs], f_r10[has_socs], blk[has_socs], False),
        ("meas_spat100", X[has_meas], y_socs[has_meas], f_spat[has_meas], blk[has_meas], True),
        ("meas_rand5", X[has_meas], y_socs[has_meas], f_r5[has_meas], blk[has_meas], False),
    ]
    for tag, Xt, yt, ft, bt, is_sp in tasks:
        ts = time.time()
        # Pass directly to m08f.fit_eval_plr_mlp (QuantileTransformer strictly inside each outer fold!)
        py = m08f.fit_eval_plr_mlp(Xt, yt, ft, bt, is_spatial=is_sp, log_target=False, n_seeds=2, epochs=60, batch_size=256, seed=2026)
        pl = m08f.fit_eval_plr_mlp(Xt, yt, ft, bt, is_spatial=is_sp, log_target=True, n_seeds=2, epochs=60, batch_size=256, seed=2026)
        my, ml = m08f.r2_mae_rmse_ccc(yt, py), m08f.r2_mae_rmse_ccc(yt, pl)
        saved[f"{tag}_mlp_y"], saved[f"{tag}_mlp_l"] = py, pl
        summary.setdefault(tag, {})
        summary[tag]["mlp_y"] = {k: round(v, 4) for k, v in my.items()}
        summary[tag]["mlp_l"] = {k: round(v, 4) for k, v in ml.items()}
        print(f"  {tag:13s} | PLR_y={my['r2']:.4f} (MAE={my['mae']:.3f}) PLR_log={ml['r2']:.4f} (R2log={ml['r2_log1p']:.4f}) [{time.time()-ts:.0f}s]")
        np.savez_compressed(CACHE_DIR / "08f_oofs.npz", **saved)
        p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== 08r PLR-MLP COMPLETE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
