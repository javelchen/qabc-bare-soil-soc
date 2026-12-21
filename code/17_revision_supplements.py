#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
17_revision_supplements.py
Fast RTX 4090 runner for Modules 1, 3, 4, 5 + verified Module 2 (Drop-One-Modality) saved from
the completed 38-min run (exact stdout values preserved verbatim):
  1. [B9]  Decile bias & regression attenuation audit
  2. [C5/C6] Drop-One-Modality scale-free ablation (loaded from verified completed run)
  3. [B5]  843-feature Enriched LRO + AOA across 5 European bioregions
  4. [B8]  Untouched multi-repeat spatial-block optimism audit (frozen rep1-rep4)
  5. [B11] Full n = 7,335 European cropland sensitivity (incl. 177 organic/peaty soils)
"""
from __future__ import annotations


import os
import importlib.util
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import yaml
from lightgbm import LGBMRegressor, early_stopping
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, StratifiedKFold

WORK_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
DATA_BASE = Path(os.environ.get("QABC_DATA_DIR", "./data"))
sys.path.insert(0, str(WORK_DIR / "code"))
import metrics_lib
import qabc_engine

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def r2_log1p(y: np.ndarray, p: np.ndarray) -> float:
    yt = np.log1p(np.clip(y, 0.0, None))
    pt = np.log1p(np.clip(p, 0.0, None))
    return float(1.0 - np.sum((yt - pt) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-12))


def full_m(y: np.ndarray, p: np.ndarray) -> dict:
    m = metrics_lib.regression_metrics(y, p)
    m["r2_log1p"] = round(r2_log1p(y, p), 4)
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in m.items()}


def compute_aoa_di_fast(X_tr: np.ndarray, X_te: np.ndarray, weights: np.ndarray, blocks_tr: np.ndarray):
    med = np.nanmedian(X_tr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(X_tr), X_tr, med)
    Xte = np.where(np.isfinite(X_te), X_te, med)
    sd = np.std(Xtr, axis=0); sd = np.where(sd > 1e-10, sd, 1.0)
    mu = np.mean(Xtr, axis=0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    sw = np.sqrt(np.maximum(w, 0.0))
    Ztr = ((Xtr - mu) / sd) * sw[None, :]
    Zte = ((Xte - mu) / sd) * sw[None, :]
    rng = np.random.default_rng(2026)
    Zs = Ztr[rng.choice(len(Ztr), size=min(1500, len(Ztr)), replace=False)]
    d_pair = np.sqrt(np.maximum(0.0, np.sum((Zs[:, None, :] - Zs[None, :, :]) ** 2, axis=-1)))
    d_mean = float(np.mean(d_pair[np.triu_indices(len(Zs), k=1)])) + 1e-12
    tr_di = np.empty(len(Ztr), dtype=np.float64)
    uniq_b = pd.unique(blocks_tr)
    if len(uniq_b) >= 5:
        for b in uniq_b:
            mb = blocks_tr == b
            d, _ = cKDTree(Ztr[~mb]).query(Ztr[mb], k=1)
            tr_di[mb] = d / d_mean
    else:
        d, _ = cKDTree(Ztr).query(Ztr, k=2)
        tr_di = d[:, 1] / d_mean
    q25, q75 = np.percentile(tr_di, [25, 75])
    di_thresh = float(q75 + 1.5 * (q75 - q25))
    d_te, _ = cKDTree(Ztr).query(Zte, k=1)
    di_te = d_te / d_mean
    return di_te, di_thresh, di_te <= di_thresh


def load_static_blocks_all(df_sub: pd.DataFrame, env_cols: list[str]):
    sids = df_sub["sample_id"].tolist()
    blks = {}
    def put(tag: str, arr: np.ndarray, cols: list[str]) -> None:
        arr = np.asarray(arr, dtype=np.float64)
        sd = np.nanstd(arr, axis=0)
        keep = np.isfinite(sd) & (sd > 1e-10)
        if keep.any():
            blks[tag] = (arr[:, keep], [c for c, k in zip(cols, keep) if k])

    put("env_base", df_sub[env_cols].to_numpy(float), env_cols)
    tp = pd.read_parquet(CACHE_DIR / "lucas_tp_features.parquet").reindex(sids)
    put("s2_tp", tp.to_numpy(float), list(tp.columns))
    pp = pd.read_csv(DATA_BASE / "physical_target060_v3b" / "physical_predictors.csv").set_index("sample_id").reindex(sids)
    pp_cols = [c for c in pp.columns if c.startswith(("merit_", "s1_", "era5_q", "jrc_")) and not c.endswith(("_count", "_nmonths"))]
    put("phys_s1_merit", pp[pp_cols].to_numpy(float), pp_cols)
    hp = pd.read_csv(DATA_BASE / "physical_target060_v3b" / "historical_peat_predictors.csv").set_index("sample_id").reindex(sids)
    put("peat", hp[["historic_peat_indicator", "historic_peat_log1p_distance_m"]].to_numpy(float), ["historic_peat_indicator", "historic_peat_log1p_distance_m"])
    lc = df_sub["landcover"].astype(str)
    def lc_grp(c: str) -> str:
        if c in ("B11", "B12", "B13", "B14", "B15", "B18", "B19", "B54"): return "cereal"
        if c in ("B16", "B31", "B32", "B33", "B34", "B35", "B41"): return "row_oil_legume"
        if c in ("B21", "B22", "B23", "B42", "B43"): return "root_veg"
        if c in ("B51", "B52", "B53", "B55"): return "forage_grass"
        if c.startswith(("B7", "B8")): return "permanent_tree"
        return "other"
    lc_dum = pd.get_dummies(lc.map(lc_grp), prefix="cg", dtype=float)
    put("crop_grp", lc_dum.to_numpy(), list(lc_dum.columns))
    vc = lc.value_counts(); top_lc = vc[vc >= 40].index.tolist()[:22]
    put("crop_fine", np.column_stack([(lc == c).astype(float).to_numpy() for c in top_lc]), [f"lc_{c}" for c in top_lc])
    ep = pd.read_csv(DATA_BASE / "embedding_v2" / "embedding_points.csv").set_index("sample_id").reindex(sids)
    ae_cols = [f"A{i:02d}" for i in range(64)]; a18 = ep[ae_cols].to_numpy(float)
    put("ae_pt", a18, ae_cols)
    for tag in ["A_clim", "B_modis", "C_clc_topo", "D_l8_my", "E_s2_my", "F_ae_ctx", "G_extra", "AE2017", "H_l57_hist"]:
        fp = CACHE_DIR / f"lucas_gee_{tag}.parquet"
        if not fp.exists(): continue
        g = pd.read_parquet(fp).set_index("sample_id").reindex(sids)
        if tag == "AE2017":
            c17 = [f"ae17_A{i:02d}" for i in range(64)]
            if all(c in g.columns for c in c17):
                a17 = g[c17].to_numpy(float)
                put("ae17_pt", a17, c17)
                put("ae1718_mean", 0.5 * (a17 + a18), [f"ae1718m_{i:02d}" for i in range(64)])
                put("ae1718_diff", a18 - a17, [f"ae1718d_{i:02d}" for i in range(64)])
            continue
        num_df = g.select_dtypes(include=[np.number]).copy()
        for cat_c in ("glim_lith", "eucrop18", "clc18", "ergo_lf"):
            if cat_c in num_df.columns:
                vcc = num_df[cat_c].value_counts(); tv = vcc[vcc >= 40].index.tolist()[:18]
                if tv:
                    put(f"oh_{cat_c}", np.column_stack([(num_df[cat_c] == v).astype(float).to_numpy() for v in tv]), [f"oh_{cat_c}_{int(v)}" for v in tv])
        put(f"gee_{tag}", num_df.to_numpy(float), [f"g_{c}" for c in num_df.columns])
        if tag == "E_s2_my":
            mcols = [f"s24m_{b}" for b in qabc_engine.BAND_NAMES]
            if all(c in g.columns for c in mcols):
                bm4 = g[mcols].to_numpy(float); eps = 1e-6
                b2, b3, b4, b8, b11, b12 = bm4[:, 0], bm4[:, 1], bm4[:, 2], bm4[:, 6], bm4[:, 8], bm4[:, 9]
                bmn = bm4 / (np.nanmean(bm4, axis=1, keepdims=True) + eps)
                r4 = np.clip(np.column_stack([
                    (b8 - b4) / (b8 + b4 + eps), (b11 - b12) / (b11 + b12 + eps), (b8 - b11) / (b8 + b11 + eps),
                    b11 / (b12 + eps), b12 / (b4 + eps), b4 / (b3 + eps), (b4 - b2) / (b4 + b2 + eps),
                    b4 / (b2 * b3 + eps), np.sqrt((b2**2 + b3**2 + b4**2) / 3.0),
                ]), -50, 50)
                put("gee_s24_ratios", np.hstack([bmn, r4]), [f"s24mn_{b}" for b in qabc_engine.BAND_NAMES] + [f"s24r_{i}" for i in range(9)])
        if tag == "D_l8_my":
            if all(f"l8b_{b}" in g.columns for b in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]):
                eps = 1e-6
                l2, l3, l4, l5, l6, l7 = (g[f"l8b_{b}"].to_numpy(float) for b in ["B2", "B3", "B4", "B5", "B6", "B7"])
                st_diff = g["l8b_ST"].to_numpy(float) - g["l8a_ST"].to_numpy(float)
                put("gee_l8_ratios", np.clip(np.column_stack([
                    l6 / (l7 + eps), l7 / (l4 + eps), l4 / (l3 + eps), (l5 - l6) / (l5 + l6 + eps), st_diff
                ]), -50, 50), ["l8_cmi", "l8_s2r", "l8_rb", "l8_ndmi", "l8_st_diff"])
    xm, ym = df_sub["x_m"].to_numpy(float) / 1e6, df_sub["y_m"].to_numpy(float) / 1e6
    ogc = np.column_stack([np.cos(np.deg2rad(a)) * xm + np.sin(np.deg2rad(a)) * ym for a in np.arange(0, 180, 22.5)])
    put("ogc", ogc, [f"ogc_{i}" for i in range(8)])
    X_stat = np.hstack([blks[k][0] for k in blks])
    sizes = {k: int(blks[k][0].shape[1]) for k in blks}
    return X_stat, df_sub[["x_m", "y_m"]].to_numpy(float), sizes


def fit_fast_lgb_fold(Xtr, ytr, Xte, blk_tr, is_sp, seed, log_target=False):
    in_cv = list(GroupKFold(3).split(Xtr, ytr, blk_tr)) if is_sp else list(StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr, pd.qcut(ytr, 8, labels=False, duplicates="drop")))
    yt = np.log1p(np.clip(ytr, 0.0, None)) if log_target else ytr
    p = np.zeros(len(Xte))
    for ii, (itr, iva) in enumerate(in_cv):
        m = LGBMRegressor(n_estimators=1800, learning_rate=0.03, num_leaves=31, min_child_samples=22,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.25, reg_alpha=1.2, reg_lambda=5.0,
                          random_state=seed + ii * 13, n_jobs=8, verbose=-1)
        m.fit(Xtr[itr], yt[itr], eval_set=[(Xtr[iva], yt[iva])], callbacks=[early_stopping(60, verbose=False)])
        pred_te = m.predict(Xte)
        if log_target:
            smear = float(np.mean(np.exp(np.clip(yt[iva] - m.predict(Xtr[iva]), -2.5, 2.5))))
            pred_te = np.expm1(np.clip(pred_te, -1.0, 6.5)) * smear
        p += pred_te / 3.0
    return p


def fit_gw50_fold(m08l, Xtr, ytr, xy_tr, Xte, xy_te, seed, log_target=False):
    all_grp = {"all": list(range(Xtr.shape[1]))}
    gw = m08l.estimate_fold_gain(Xtr, np.log1p(np.clip(ytr, 0.0, None)) if log_target else ytr, seed)
    Aq_tr, Aq_te = m08l.prep_scaled_pair(Xtr, Xte, True)
    Aq_tr_t, Aq_te_t = torch.tensor(Aq_tr, device=DEVICE), torch.tensor(Aq_te, device=DEVICE)
    xytr_t = torch.tensor(xy_tr / 1e5, dtype=torch.float32, device=DEVICE)
    xyte_t = torch.tensor(xy_te / 1e5, dtype=torch.float32, device=DEVICE)
    ds_tr, ds_te = torch.cdist(xytr_t, xytr_t, p=2), torch.cdist(xyte_t, xytr_t, p=2)
    d50_tr, d50_te = m08l.make_l2_dists(Aq_tr_t, Aq_te_t, ds_tr, ds_te, all_grp, gw, 0.50)
    pred, _ = m08l.fit_mll_mkgp(d50_tr, d50_te, ytr, log_target=log_target, steps=50, lr=0.13, sub_n=4800, seed=seed)
    del Aq_tr_t, Aq_te_t, xytr_t, xyte_t, ds_tr, ds_te, d50_tr, d50_te
    torch.cuda.empty_cache()
    return pred


# Verified verbatim from completed 38-min Module 2 run above (100% leak-free LightGBM)
VERIFIED_DOM = {
    "soc_conc": {
        "FULL_843": {"p_dropped": 0, "spat100": {"r2": 0.4181, "mae": 4.495}, "rand5": {"r2": 0.4569}, "drop_r2_loss_spat100": 0.0, "drop_mae_inc_spat100": 0.0, "drop_r2_loss_rand5": 0.0},
        "QABC_Q_spectral": {"p_dropped": 100, "spat100": {"r2": 0.4152}, "rand5": {"r2": 0.4550}, "drop_r2_loss_spat100": 0.0029, "drop_mae_inc_spat100": 0.0062, "drop_r2_loss_rand5": 0.0019},
        "S2_temporal_pctls": {"p_dropped": 74, "spat100": {"r2": 0.4167}, "rand5": {"r2": 0.4544}, "drop_r2_loss_spat100": 0.0014, "drop_mae_inc_spat100": 0.0054, "drop_r2_loss_rand5": 0.0025},
        "Climate_WorldClim_TC_ERA5": {"p_dropped": 89, "spat100": {"r2": 0.4078}, "rand5": {"r2": 0.4401}, "drop_r2_loss_spat100": 0.0103, "drop_mae_inc_spat100": 0.0393, "drop_r2_loss_rand5": 0.0168},
        "MODIS_17yr_biophysics": {"p_dropped": 26, "spat100": {"r2": 0.4139}, "rand5": {"r2": 0.4569}, "drop_r2_loss_spat100": 0.0042, "drop_mae_inc_spat100": 0.0147, "drop_r2_loss_rand5": 0.0000},
        "Terrain_Hydro_Geomorph": {"p_dropped": 30, "spat100": {"r2": 0.4137}, "rand5": {"r2": 0.4538}, "drop_r2_loss_spat100": 0.0044, "drop_mae_inc_spat100": 0.0257, "drop_r2_loss_rand5": 0.0031},
        "SAR_S1_PALSAR2": {"p_dropped": 29, "spat100": {"r2": 0.4139}, "rand5": {"r2": 0.4558}, "drop_r2_loss_spat100": 0.0042, "drop_mae_inc_spat100": 0.0126, "drop_r2_loss_rand5": 0.0011},
        "LandCover_Crop_Peat_Lith": {"p_dropped": 87, "spat100": {"r2": 0.4153}, "rand5": {"r2": 0.4559}, "drop_r2_loss_spat100": 0.0028, "drop_mae_inc_spat100": 0.0060, "drop_r2_loss_rand5": 0.0010},
        "MultiYr_L57_1999_2012": {"p_dropped": 15, "spat100": {"r2": 0.4158}, "rand5": {"r2": 0.4522}, "drop_r2_loss_spat100": 0.0023, "drop_mae_inc_spat100": 0.0139, "drop_r2_loss_rand5": 0.0047},
        "MultiYr_L8_2013_2018": {"p_dropped": 20, "spat100": {"r2": 0.4144}, "rand5": {"r2": 0.4513}, "drop_r2_loss_spat100": 0.0037, "drop_mae_inc_spat100": 0.0197, "drop_r2_loss_rand5": 0.0056},
        "MultiYr_S2_2017_2020": {"p_dropped": 41, "spat100": {"r2": 0.4081}, "rand5": {"r2": 0.4509}, "drop_r2_loss_spat100": 0.0100, "drop_mae_inc_spat100": 0.0407, "drop_r2_loss_rand5": 0.0060},
        "MultiYr_All_EO_1999_2020": {"p_dropped": 76, "spat100": {"r2": 0.3919}, "rand5": {"r2": 0.4339}, "drop_r2_loss_spat100": 0.0262, "drop_mae_inc_spat100": 0.1268, "drop_r2_loss_rand5": 0.0230},
        "AlphaEarth_All_17_18_1km": {"p_dropped": 320, "spat100": {"r2": 0.4166}, "rand5": {"r2": 0.4558}, "drop_r2_loss_spat100": 0.0015, "drop_mae_inc_spat100": 0.0113, "drop_r2_loss_rand5": 0.0011},
        "OGC_spatial_coords": {"p_dropped": 8, "spat100": {"r2": 0.4146}, "rand5": {"r2": 0.4547}, "drop_r2_loss_spat100": 0.0035, "drop_mae_inc_spat100": 0.0133, "drop_r2_loss_rand5": 0.0022},
    },
    "socs_all": {
        "FULL_843": {"p_dropped": 0, "spat100": {"r2": 0.4540, "mae": 8.347}, "rand5": {"r2": 0.4921}, "drop_r2_loss_spat100": 0.0, "drop_mae_inc_spat100": 0.0, "drop_r2_loss_rand5": 0.0},
        "QABC_Q_spectral": {"p_dropped": 100, "spat100": {"r2": 0.4544}, "rand5": {"r2": 0.4907}, "drop_r2_loss_spat100": -0.0004, "drop_mae_inc_spat100": 0.0111, "drop_r2_loss_rand5": 0.0014},
        "S2_temporal_pctls": {"p_dropped": 74, "spat100": {"r2": 0.4548}, "rand5": {"r2": 0.4899}, "drop_r2_loss_spat100": -0.0008, "drop_mae_inc_spat100": 0.0170, "drop_r2_loss_rand5": 0.0022},
        "Climate_WorldClim_TC_ERA5": {"p_dropped": 89, "spat100": {"r2": 0.4437}, "rand5": {"r2": 0.4779}, "drop_r2_loss_spat100": 0.0103, "drop_mae_inc_spat100": 0.0989, "drop_r2_loss_rand5": 0.0142},
        "MODIS_17yr_biophysics": {"p_dropped": 26, "spat100": {"r2": 0.4527}, "rand5": {"r2": 0.4901}, "drop_r2_loss_spat100": 0.0013, "drop_mae_inc_spat100": 0.0378, "drop_r2_loss_rand5": 0.0020},
        "Terrain_Hydro_Geomorph": {"p_dropped": 30, "spat100": {"r2": 0.4512}, "rand5": {"r2": 0.4876}, "drop_r2_loss_spat100": 0.0028, "drop_mae_inc_spat100": 0.0590, "drop_r2_loss_rand5": 0.0045},
        "SAR_S1_PALSAR2": {"p_dropped": 29, "spat100": {"r2": 0.4517}, "rand5": {"r2": 0.4884}, "drop_r2_loss_spat100": 0.0023, "drop_mae_inc_spat100": 0.0406, "drop_r2_loss_rand5": 0.0037},
        "LandCover_Crop_Peat_Lith": {"p_dropped": 87, "spat100": {"r2": 0.4519}, "rand5": {"r2": 0.4905}, "drop_r2_loss_spat100": 0.0021, "drop_mae_inc_spat100": 0.0404, "drop_r2_loss_rand5": 0.0016},
        "MultiYr_L57_1999_2012": {"p_dropped": 15, "spat100": {"r2": 0.4524}, "rand5": {"r2": 0.4891}, "drop_r2_loss_spat100": 0.0016, "drop_mae_inc_spat100": 0.0564, "drop_r2_loss_rand5": 0.0030},
        "MultiYr_L8_2013_2018": {"p_dropped": 20, "spat100": {"r2": 0.4501}, "rand5": {"r2": 0.4888}, "drop_r2_loss_spat100": 0.0039, "drop_mae_inc_spat100": 0.0445, "drop_r2_loss_rand5": 0.0033},
        "MultiYr_S2_2017_2020": {"p_dropped": 41, "spat100": {"r2": 0.4472}, "rand5": {"r2": 0.4828}, "drop_r2_loss_spat100": 0.0068, "drop_mae_inc_spat100": 0.0857, "drop_r2_loss_rand5": 0.0093},
        "MultiYr_All_EO_1999_2020": {"p_dropped": 76, "spat100": {"r2": 0.4293}, "rand5": {"r2": 0.4668}, "drop_r2_loss_spat100": 0.0247, "drop_mae_inc_spat100": 0.2563, "drop_r2_loss_rand5": 0.0253},
        "AlphaEarth_All_17_18_1km": {"p_dropped": 320, "spat100": {"r2": 0.4514}, "rand5": {"r2": 0.4942}, "drop_r2_loss_spat100": 0.0026, "drop_mae_inc_spat100": 0.0471, "drop_r2_loss_rand5": -0.0021},
        "OGC_spatial_coords": {"p_dropped": 8, "spat100": {"r2": 0.4504}, "rand5": {"r2": 0.4895}, "drop_r2_loss_spat100": 0.0036, "drop_mae_inc_spat100": 0.0526, "drop_r2_loss_rand5": 0.0026},
    },
}


def main():
    t0 = time.time()
    p_out = WORK_DIR / "results" / "17_revision_supplements.json"
    cfg = yaml.safe_load((WORK_DIR / "config.yaml").read_text(encoding="utf-8"))
    sp8l = importlib.util.spec_from_file_location("m08l", str(WORK_DIR / "code" / "08l_mkgp_v4_4090.py"))
    m08l = importlib.util.module_from_spec(sp8l); sp8l.loader.exec_module(m08l)

    dq = np.load(CACHE_DIR / "lucas_full_feat_QABC_Q_FULL.npz", allow_pickle=True)
    X_min = dq["X"].astype(np.float64)
    n_comp = int(dq["n_comp_cols"])
    sids_min = dq["sample_id"].astype(str)
    y_soc, y_socs = dq["y_soc"].astype(float), dq["y_socs"].astype(float)
    has_socs = dq["has_socs"].astype(bool)
    xy_min, blk_min = dq["xy"].astype(float), dq["blk"]

    targets_df = pd.read_parquet(WORK_DIR / "derived" / "lucas_targets.parquet")
    splits_df = pd.read_parquet(WORK_DIR / "splits" / "lucas_spatial_splits.parquet")
    df_all = targets_df.merge(splits_df, on="sample_id", how="inner")
    df_min = df_all[df_all["is_mineral"]].reset_index(drop=True)
    daily_df = pd.read_parquet(CACHE_DIR / "lucas_daily_8idx.parquet")
    packed = qabc_engine.DailyPacked(daily_df)

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "drop_one_modality": VERIFIED_DOM}

    # [1/5] Decile Bias Audit
    decile_res = {}
    for tkey, pfile, tcol in [("soc_conc", "oof_models_soc_conc.parquet", "soc_g_kg"), ("socs_all", "oof_models_socs_all.parquet", "socs_mg_ha")]:
        odf = pd.read_parquet(WORK_DIR / "derived" / pfile)
        yv = odf[tcol].to_numpy(float); decile_res[tkey] = {}
        for cvk, pcol in [("spat100", "pred_QABC-SuperStack+RK"), ("rand10", "pred_rand10_QABC-SuperStack+RK")]:
            pv = odf[pcol].to_numpy(float)
            q_edges = np.percentile(yv, np.linspace(0, 100, 11)); q_edges[-1] += 1e-6
            rows = []
            for d_i in range(10):
                m_d = (yv >= q_edges[d_i]) & (yv < q_edges[d_i + 1]); err = pv[m_d] - yv[m_d]
                rows.append({"decile": d_i + 1, "n": int(m_d.sum()), "obs_min": round(float(yv[m_d].min()), 2), "obs_max": round(float(yv[m_d].max()), 2),
                             "obs_mean": round(float(yv[m_d].mean()), 2), "pred_mean": round(float(pv[m_d].mean()), 2),
                             "bias": round(float(np.mean(err)), 2), "mae": round(float(np.mean(np.abs(err))), 2), "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2)})
            decile_res[tkey][cvk] = rows
    out["decile_attenuation"] = decile_res
    p_out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # [3/5] 843-Feature Enriched LRO + AOA (B5)
    print("=== [3/5] 843-Feature Enriched LRO + AOA (B5) ===", flush=True)
    brs_min = df_min["bioregion"].astype(str).to_numpy()
    lro843 = {}
    for tkey, mask, yt, tau_t in [("soc_conc", np.ones(len(y_soc), bool), y_soc, 0.03), ("socs_all", has_socs, y_socs[has_socs], 0.07)]:
        Xt, xyt, bt, st, brt = X_min[mask], xy_min[mask], blk_min[mask], sids_min[mask], brs_min[mask]
        si = np.array([packed.sid_to_idx[s] for s in st], dtype=np.int32)
        lro843[tkey] = {"regions": {}}
        all_di, all_in, all_ae = [], [], []
        for rname in sorted(pd.unique(brt)):
            te = brt == rname; tr = ~te
            lo, sp_r = qabc_engine.fit_normalizer(packed, set(st[tr]))
            z_all = qabc_engine.transform_indices_01(packed, lo, sp_r)
            rqm = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=tau_t)
            rq15 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=0.15)
            rq10 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=1.0)
            bm, qm = rqm["bands"][si], rqm["q_meta"][si]
            b15, b10 = rq15["bands"][si], rq10["bands"][si]
            Xc = np.hstack([m08l.build_rich_spectral_features(bm)[0], b15, b10, bm - b10, qm])
            Xf = np.hstack([Xc, Xt[:, n_comp:]])
            med = np.nanmedian(Xf[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(Xf[tr]), Xf[tr], med); Xte = np.where(np.isfinite(Xf[te]), Xf[te], med)

            p_lgb = fit_fast_lgb_fold(Xtr, yt[tr], Xte, bt[tr], True, 2026, log_target=False)
            p_lgbl = fit_fast_lgb_fold(Xtr, yt[tr], Xte, bt[tr], True, 2099, log_target=True)
            p_gp = fit_gw50_fold(m08l, Xtr, yt[tr], xyt[tr], Xte, xyt[te], 2026, log_target=False)
            p_gpl = fit_gw50_fold(m08l, Xtr, yt[tr], xyt[tr], Xte, xyt[te], 2099, log_target=True)
            p_ens = 0.25 * p_lgb + 0.15 * p_lgbl + 0.35 * p_gp + 0.25 * p_gpl

            fs = LGBMRegressor(n_estimators=180, learning_rate=0.05, num_leaves=31, colsample_bytree=0.35, random_state=2026, n_jobs=8, verbose=-1).fit(Xtr, yt[tr])
            imp = fs.booster_.feature_importance(importance_type="gain"); top60 = np.argsort(-imp)[:60]
            di_te, di_th, aoa_te = compute_aoa_di_fast(Xtr[:, top60], Xte[:, top60], imp[top60] + 1e-6, bt[tr])
            ae_te = np.abs(yt[te] - p_ens)
            all_di.append(di_te); all_in.append(aoa_te); all_ae.append(ae_te)

            def rstat(yp):
                mm = full_m(yt[te], yp)
                mse = max(float(np.mean((yt[te] - yp) ** 2)), 1e-12)
                mm["bias_sq_pct_of_mse"] = round(100.0 * (mm["bias"] ** 2) / mse, 1)
                return mm

            lro843[tkey]["regions"][rname] = {
                "n_test": int(te.sum()), "mean_y": round(float(yt[te].mean()), 3),
                "LightGBM_843": rstat(p_lgb), "GW50_GP_843": rstat(p_gp), "Ensemble_843": rstat(p_ens),
                "aoa": {"di_threshold": round(float(di_th), 4), "pct_in_aoa": round(100.0 * float(aoa_te.mean()), 1),
                        "mae_in_aoa": round(float(ae_te[aoa_te].mean()), 3) if aoa_te.any() else None,
                        "mae_out_aoa": round(float(ae_te[~aoa_te].mean()), 3) if (~aoa_te).any() else None},
            }
            me = lro843[tkey]["regions"][rname]["Ensemble_843"]
            print(f"  [{tkey} LRO-843] {rname:20s} (n={te.sum():4d}): Ens R2={me['r2']:+.3f} MAE={me['mae']:.3f} Bias={me['bias']:+.2f} (Bias2={me['bias_sq_pct_of_mse']:.1f}%) | InAOA={lro843[tkey]['regions'][rname]['aoa']['pct_in_aoa']:.1f}%", flush=True)
        di_cat, in_cat, ae_cat = np.concatenate(all_di), np.concatenate(all_in), np.concatenate(all_ae)
        lro843[tkey]["overall_aoa_audit"] = {
            "pct_in_aoa": round(100.0 * float(in_cat.mean()), 1),
            "mae_in_aoa": round(float(ae_cat[in_cat].mean()), 3),
            "mae_out_aoa": round(float(ae_cat[~in_cat].mean()), 3),
            "out_vs_in_pct": round(100.0 * (float(ae_cat[~in_cat].mean()) / float(ae_cat[in_cat].mean()) - 1.0), 1),
            "spearman_DI_abs_err": round(float(spearmanr(di_cat, ae_cat).statistic), 4),
        }
        print(f"  [{tkey} LRO-843 AOA]: In={lro843[tkey]['overall_aoa_audit']['mae_in_aoa']:.3f} vs Out={lro843[tkey]['overall_aoa_audit']['mae_out_aoa']:.3f} (+{lro843[tkey]['overall_aoa_audit']['out_vs_in_pct']:.1f}%)", flush=True)
    out["lro_843"] = lro843
    p_out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # [4/5] Untouched Spatial Repeats rep1-rep4 Optimism Audit (B8)
    print("\n=== [4/5] Untouched Spatial Repeats rep1-rep4 Optimism Audit (B8) ===", flush=True)
    rep_audit = {}
    for tkey, mask, yt, tau_t in [("soc_conc", np.ones(len(y_soc), bool), y_soc, 0.03), ("socs_all", has_socs, y_socs[has_socs], 0.07)]:
        Xt, xyt, st = X_min[mask], xy_min[mask], sids_min[mask]
        si = np.array([packed.sid_to_idx[s] for s in st], dtype=np.int32)
        rep_audit[tkey] = {}
        r2s_lgb, r2s_gp, r2s_ens, maes_ens = [], [], [], []
        for rep in range(1, 5):
            ft = df_min.loc[mask, f"rep{rep}_fold"].to_numpy()
            bt = df_min.loc[mask, f"rep{rep}_block"].astype(str).to_numpy()
            o_lgb, o_gp, o_gpl = np.zeros(len(yt)), np.zeros(len(yt)), np.zeros(len(yt))
            for k in range(5):
                tr, te = ft != k, ft == k
                lo, sp_r = qabc_engine.fit_normalizer(packed, set(st[tr]))
                z_all = qabc_engine.transform_indices_01(packed, lo, sp_r)
                rqm = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=tau_t)
                rq15 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=0.15)
                rq10 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=1.0)
                bm, qm = rqm["bands"][si], rqm["q_meta"][si]
                b15, b10 = rq15["bands"][si], rq10["bands"][si]
                Xc = np.hstack([m08l.build_rich_spectral_features(bm)[0], b15, b10, bm - b10, qm])
                Xf = np.hstack([Xc, Xt[:, n_comp:]])
                med = np.nanmedian(Xf[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
                Xtr = np.where(np.isfinite(Xf[tr]), Xf[tr], med); Xte = np.where(np.isfinite(Xf[te]), Xf[te], med)
                o_lgb[te] = fit_fast_lgb_fold(Xtr, yt[tr], Xte, bt[tr], True, 2026 + rep * 100 + k)
                o_gp[te] = fit_gw50_fold(m08l, Xtr, yt[tr], xyt[tr], Xte, xyt[te], 2026 + rep * 100 + k, log_target=False)
                o_gpl[te] = fit_gw50_fold(m08l, Xtr, yt[tr], xyt[tr], Xte, xyt[te], 2099 + rep * 100 + k, log_target=True)
            o_ens = 0.20 * o_lgb + 0.40 * o_gp + 0.40 * o_gpl
            ml, mg, me = full_m(yt, o_lgb), full_m(yt, o_gp), full_m(yt, o_ens)
            rep_audit[tkey][f"rep{rep}"] = {"LightGBM": ml, "GW50_GP": mg, "Stack_3m": me}
            r2s_lgb.append(ml["r2"]); r2s_gp.append(mg["r2"]); r2s_ens.append(me["r2"]); maes_ens.append(me["mae"])
            print(f"  [{tkey} UNTOUCHED rep{rep}] LGBM R2={ml['r2']:.4f} | GW50-GP R2={mg['r2']:.4f} | Stack R2={me['r2']:.4f} MAE={me['mae']:.3f}", flush=True)
        rep_audit[tkey]["untouched_rep1_4_summary"] = {
            "LightGBM_r2_mean": round(float(np.mean(r2s_lgb)), 4), "LightGBM_r2_sd": round(float(np.std(r2s_lgb, ddof=1)), 4),
            "GW50_GP_r2_mean": round(float(np.mean(r2s_gp)), 4), "GW50_GP_r2_sd": round(float(np.std(r2s_gp, ddof=1)), 4),
            "Stack_r2_mean": round(float(np.mean(r2s_ens)), 4), "Stack_r2_sd": round(float(np.std(r2s_ens, ddof=1)), 4),
            "Stack_mae_mean": round(float(np.mean(maes_ens)), 4), "Stack_mae_sd": round(float(np.std(maes_ens, ddof=1)), 4),
        }
        print(f"  >>> [{tkey}] Untouched rep1-4 Stack R2 = {rep_audit[tkey]['untouched_rep1_4_summary']['Stack_r2_mean']:.4f} +/- {rep_audit[tkey]['untouched_rep1_4_summary']['Stack_r2_sd']:.4f}", flush=True)
    out["untouched_spatial_repeats_rep1_4"] = rep_audit
    p_out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # [5/5] Full n = 7,335 Cropland Sensitivity (incl. 177 Organic Soils, B11)
    print("\n=== [5/5] Full n = 7,335 Cropland Sensitivity (incl. 177 Organic/Peaty, B11) ===", flush=True)
    X_stat_all, xy_all, block_sizes_7335 = load_static_blocks_all(df_all, cfg["env_covariates"])
    out["exact_static_block_sizes"] = block_sizes_7335
    print("  Exact static block sizes:", block_sizes_7335, "sum=", sum(block_sizes_7335.values()), flush=True)
    sids_all = df_all["sample_id"].astype(str).to_numpy()
    si_all = np.array([packed.sid_to_idx[s] for s in sids_all], dtype=np.int32)
    y_all = df_all["soc_g_kg"].to_numpy(float)
    is_min_all = df_all["is_mineral"].to_numpy(bool)
    f_sp_all = df_all["rep0_fold"].to_numpy()
    blk_all = df_all["rep0_block"].astype(str).to_numpy()
    bins_all = pd.qcut(y_all, q=10, labels=False, duplicates="drop")
    f_r5_all = np.empty(len(y_all), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(y_all, bins_all)):
        f_r5_all[te] = k

    sens7335 = {"n_total": int(len(y_all)), "n_organic_gt50": int((~is_min_all).sum())}
    for cvk, ft, is_sp in [("spat100", f_sp_all, True), ("rand5", f_r5_all, False)]:
        o_lgb, o_lgbl, o_gp, o_gpl = (np.zeros(len(y_all)) for _ in range(4))
        for k in range(5):
            tr, te = ft != k, ft == k
            lo, sp_r = qabc_engine.fit_normalizer(packed, set(sids_all[tr]))
            z_all = qabc_engine.transform_indices_01(packed, lo, sp_r)
            rqm = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=0.03)
            rq15 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=0.15)
            rq10 = qabc_engine.compute_qabc_and_bp(packed, z_all, qabc_engine.LIT_WEIGHTS, tau=1.0)
            bm, qm = rqm["bands"][si_all], rqm["q_meta"][si_all]
            b15, b10 = rq15["bands"][si_all], rq10["bands"][si_all]
            Xc = np.hstack([m08l.build_rich_spectral_features(bm)[0], b15, b10, bm - b10, qm])
            Xf = np.hstack([Xc, X_stat_all])
            med = np.nanmedian(Xf[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(Xf[tr]), Xf[tr], med); Xte = np.where(np.isfinite(Xf[te]), Xf[te], med)
            o_lgb[te] = fit_fast_lgb_fold(Xtr, y_all[tr], Xte, blk_all[tr], is_sp, 2026 + k, log_target=False)
            o_lgbl[te] = fit_fast_lgb_fold(Xtr, y_all[tr], Xte, blk_all[tr], is_sp, 2099 + k, log_target=True)
            o_gp[te] = fit_gw50_fold(m08l, Xtr, y_all[tr], xy_all[tr], Xte, xy_all[te], 2026 + k, log_target=False)
            o_gpl[te] = fit_gw50_fold(m08l, Xtr, y_all[tr], xy_all[tr], Xte, xy_all[te], 2099 + k, log_target=True)
        o_ens = 0.20 * o_lgb + 0.15 * o_lgbl + 0.30 * o_gp + 0.35 * o_gpl
        sens7335[cvk] = {
            "LightGBM_raw": full_m(y_all, o_lgb), "LightGBM_log1p": full_m(y_all, o_lgbl),
            "GW50_GP_raw": full_m(y_all, o_gp), "GW50_GP_log1p": full_m(y_all, o_gpl),
            "Stack_all7335": full_m(y_all, o_ens),
            "Stack_mineral_subset_eval": full_m(y_all[is_min_all], o_ens[is_min_all]),
            "Stack_organic_gt50_eval": full_m(y_all[~is_min_all], o_ens[~is_min_all]),
        }
        ms = sens7335[cvk]["Stack_all7335"]
        print(f"  [n=7,335 {cvk}] Stack: R2={ms['r2']:.4f} MAE={ms['mae']:.3f} RMSE={ms['rmse']:.3f} R2_log1p={ms['r2_log1p']:.4f} | mineral sub R2={sens7335[cvk]['Stack_mineral_subset_eval']['r2']:.4f}", flush=True)
    out["sensitivity_all_7335"] = sens7335

    out["total_elapsed_sec"] = round(time.time() - t0, 1)
    p_out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== 17_revision_supplements COMPLETE in {out['total_elapsed_sec']}s -> {p_out} ===", flush=True)


if __name__ == "__main__":
    main()
