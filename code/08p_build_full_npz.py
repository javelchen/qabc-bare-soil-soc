#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08p_build_full_npz.py
Fast 5-second assembler that merges ALL completed zero-SoilGrids GEE stacks
(A_clim, B_modis, C_clc_topo, D_l8_my, E_s2_my, F_ae_ctx, G_extra, AE2017, H_l57_hist)
with local EO/SCORPAN stacks and produces compressed NPZ files for QABC_Q, HF_primary,
and C0_Clear on the exact same frozen splits (f_spat, f_r5, f_r10) for 08l_mkgp_v3_4090.py.
"""
from __future__ import annotations


import os
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qabc_engine

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
WORK_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = yaml.safe_load((WORK_DIR / "config.yaml").read_text(encoding="utf-8"))
    sp8p = importlib.util.spec_from_file_location("m08p", str(WORK_DIR / "code" / "08_production_benchmark.py"))
    m08p = importlib.util.module_from_spec(sp8p); sp8p.loader.exec_module(m08p)
    sp8a = importlib.util.spec_from_file_location("m08a", str(WORK_DIR / "code" / "08a_probe_r2_ceiling.py"))
    m08a = importlib.util.module_from_spec(sp8a); sp8a.loader.exec_module(m08a)

    targets = pd.read_parquet(WORK_DIR / "derived" / "lucas_targets.parquet")
    splits = pd.read_parquet(WORK_DIR / "splits" / "lucas_spatial_splits.parquet")
    comps_all = pd.read_parquet(WORK_DIR / "derived" / "lucas_composites.parquet").set_index("sample_id")
    daily_df = pd.read_parquet(CACHE_DIR / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)

    df_min = targets.merge(splits, on="sample_id", how="inner")
    df_min = df_min[df_min["is_mineral"]].reset_index(drop=True)
    y_soc = df_min["soc_g_kg"].to_numpy(float)
    bins = pd.qcut(y_soc, q=10, labels=False, duplicates="drop")
    f_r5 = np.empty(len(df_min), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(y_soc, bins)):
        f_r5[te] = k
    f_r10 = np.empty(len(df_min), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=2026).split(y_soc, bins)):
        f_r10[te] = k

    blks, xy = m08p.load_static_enriched_blocks(df_min, cfg["env_covariates"])
    X_stat, stat_names = m08p.concat_blocks(blks, list(blks.keys()))
    print("Static blocks:", {k: blks[k][0].shape[1] for k in blks}, f"-> {X_stat.shape[1]}")

    sids = df_min["sample_id"].to_numpy()
    sid_idx = np.array([packed.sid_to_idx[s] for s in sids], dtype=np.int32)
    comps_min = comps_all.reindex(sids)

    for cm in ("QABC_Q", "HF_primary", "C0_Clear"):
        Xc, cnames = m08p.fold_safe_comp_features(cm, packed, sid_idx, set(sids), comps_min, m08a, 0.03)
        X = np.hstack([Xc, X_stat]).astype(np.float32)
        out = CACHE_DIR / f"lucas_full_feat_{cm}_FULL.npz"
        np.savez_compressed(
            out,
            X=X,
            names=np.array(cnames + stat_names, dtype=object),
            sample_id=sids.astype(object),
            n_comp_cols=int(Xc.shape[1]),
            y_soc=y_soc.astype(np.float32),
            y_socs=df_min["socs_mg_ha"].to_numpy(np.float32),
            has_socs=df_min["has_socs_all"].to_numpy(),
            has_meas=df_min["has_socs_measured_bd"].to_numpy(),
            f_spat=df_min["rep0_fold"].to_numpy(),
            f_r5=f_r5,
            f_r10=f_r10,
            xy=xy,
            blk=df_min["rep0_block"].astype(str).to_numpy(),
        )
        print(f"  Saved {out.name}: X={X.shape}")


if __name__ == "__main__":
    main()
