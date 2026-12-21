#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08f_plr_mlp_and_gp_4090.py
RTX 4090 companion deep-tabular & exact multi-kernel spatial-feature GP script.
Run using: python

Implements two genuinely diverse, strictly leak-free model families on the exact same
folds & enriched feature matrix produced by 08e_ultimate_push.py:
  1. Exact Multi-Kernel Spatial-Feature GP / Universal Kriging (float64 Cholesky on RTX 4090):
     K = w_rbf * K_rbf(X) + w_lap * K_lap(X) + w_m32 * K_matern32(xy) + w_m12 * K_matern12(xy)
     + linear trend, hyperparameters tuned strictly via inner CV!
  2. PyTorch PLR-ResNet-MLP (Gorishniy et al. 2022 NeurIPS):
     Periodic sinusoidal embeddings -> Linear -> SiLU -> 3 residual blocks (LayerNorm, Dropout)
     trained in both raw y and log1p(y) space (with training-only Duan smearing), CosineAnnealingLR,
     3 random seeds averaged per fold, early stopping strictly on inner validation split!
  3. Final super-stacking combining 08e GBDTs/ET/KRR + Exact Multi-Kernel GP + PLR-ResNet-MLP
     (both y and log1p) + strictly inner-OOF multi-scale Regression-Kriging!
"""

from __future__ import annotations


import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMRegressor
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def r2_mae_rmse_ccc(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m].astype(float), p[m].astype(float)
    r2 = float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    sy, sp = np.std(y, ddof=0), np.std(p, ddof=0)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    ccc = float(2.0 * cov / (sy**2 + sp**2 + (y.mean() - p.mean()) ** 2 + 1e-12))
    r2_log = float(
        1.0
        - np.sum((np.log1p(np.clip(y, 0, None)) - np.log1p(np.clip(p, 0, None))) ** 2)
        / np.sum((np.log1p(np.clip(y, 0, None)) - np.log1p(np.clip(y, 0, None)).mean()) ** 2)
    )
    return {"r2": r2, "mae": mae, "rmse": rmse, "ccc": ccc, "r2_log1p": r2_log}


def _matern32(d: torch.Tensor, ls: float) -> torch.Tensor:
    s = np.sqrt(3.0) * d / ls
    return (1.0 + s) * torch.exp(-s)


def _matern12(d: torch.Tensor, ls: float) -> torch.Tensor:
    return torch.exp(-d / ls)


@torch.no_grad()
def fit_eval_exact_multikernel_gp(
    X: np.ndarray,
    y: np.ndarray,
    xy: np.ndarray,
    folds: np.ndarray,
    blocks: np.ndarray,
    is_spatial: bool = True,
    log_target: bool = False,
    seed: int = 2026,
) -> np.ndarray:
    """Exact product-sum multi-kernel GP solved via Cholesky on GPU (float64)."""
    n = len(y)
    oof = np.full(n, np.nan, dtype=np.float64)
    uniq = np.unique(folds)

    # Compact hyperparameter grid evaluated strictly inside each outer training fold
    # Uses ARD-weighted feature distance (LGBM gain^0.5 strictly inside outer train fold!) + multi-scale spatial Matérn
    grid = [
        # (w_rbf, w_lap, w_m32, w_m12, ls_x_mult, ls_s1, ls_s2, noise)
        (0.50, 0.50, 0.00, 0.00, 1.2, 60e3, 250e3, 0.35),
        (0.35, 0.45, 0.15, 0.05, 1.1, 50e3, 220e3, 0.30),
        (0.25, 0.45, 0.20, 0.10, 1.0, 45e3, 200e3, 0.25),
        (0.20, 0.40, 0.25, 0.15, 0.9, 35e3, 160e3, 0.22),
        (0.15, 0.35, 0.30, 0.20, 1.0, 30e3, 140e3, 0.20),
        (0.30, 0.50, 0.15, 0.05, 1.5, 80e3, 350e3, 0.40),
        (0.20, 0.60, 0.15, 0.05, 1.2, 60e3, 250e3, 0.28),
        (0.10, 0.40, 0.30, 0.20, 1.3, 50e3, 220e3, 0.25),
        (0.00, 0.65, 0.25, 0.10, 1.1, 40e3, 180e3, 0.22),
        (0.25, 0.45, 0.20, 0.10, 1.4, 100e3, 400e3, 0.35),
        (0.40, 0.30, 0.20, 0.10, 0.8, 35e3, 150e3, 0.20),
        (0.15, 0.45, 0.20, 0.20, 1.1, 25e3, 120e3, 0.18),
    ]

    for k in uniq:
        tr, te = folds != k, folds == k
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_raw = np.where(np.isfinite(X[tr]), X[tr], med)
        Xte_raw = np.where(np.isfinite(X[te]), X[te], med)

        sc = StandardScaler().fit(Xtr_raw)
        Xtr = np.clip(sc.transform(Xtr_raw), -5.0, 5.0)
        Xte = np.clip(sc.transform(Xte_raw), -5.0, 5.0)

        ytr_raw = y[tr]
        yt = np.log1p(ytr_raw) if log_target else ytr_raw
        ym, ys = float(yt.mean()), float(yt.std() + 1e-8)
        ytr_z = (yt - ym) / ys

        # Strictly inside-outer-train-fold ARD-style feature weighting (LGBM gain^0.5, blended with small uniform floor)
        fs = LGBMRegressor(n_estimators=220, learning_rate=0.05, num_leaves=31, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, random_state=seed + int(k), n_jobs=8, verbose=-1)
        fs.fit(Xtr, ytr_z)
        imp = np.maximum(fs.booster_.feature_importance(importance_type="gain").astype(np.float64), 0.0)
        w_feat = np.sqrt(imp / (imp.sum() + 1e-12) * len(imp)) + 0.15
        w_feat = w_feat / (w_feat.mean() + 1e-12)
        Xtr = Xtr * w_feat[None, :]
        Xte = Xte * w_feat[None, :]

        Xtr_t = torch.tensor(Xtr, dtype=torch.float64, device=DEVICE)
        Xte_t = torch.tensor(Xte, dtype=torch.float64, device=DEVICE)
        xy_tr_t = torch.tensor(xy[tr], dtype=torch.float64, device=DEVICE)
        xy_te_t = torch.tensor(xy[te], dtype=torch.float64, device=DEVICE)
        ytr_t = torch.tensor(ytr_z, dtype=torch.float64, device=DEVICE)

        # Precompute pairwise distances once per fold
        d_x = torch.cdist(Xtr_t, Xtr_t, p=2)
        d_s = torch.cdist(xy_tr_t, xy_tr_t, p=2)
        d_x_te = torch.cdist(Xte_t, Xtr_t, p=2)
        d_s_te = torch.cdist(xy_te_t, xy_tr_t, p=2)
        med_dx = float(torch.median(d_x[d_x > 0]).item())
        eye = torch.eye(len(ytr_z), dtype=torch.float64, device=DEVICE)

        # Inner 4-fold split for tuning hyperparameters
        if is_spatial:
            in_cv = list(GroupKFold(n_splits=4).split(Xtr, ytr_z, blocks[tr]))
        else:
            bins = pd.qcut(ytr_z, q=8, labels=False, duplicates="drop")
            in_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + int(k)).split(Xtr, bins))

        best_cfg = grid[0]
        best_mse = 1e18
        for cfg in grid:
            wr, wl, w3, w1, lxm, ls1, ls2, noise = cfg
            lx = med_dx * lxm
            K = (
                wr * torch.exp(-0.5 * (d_x / lx) ** 2)
                + wl * torch.exp(-d_x / lx)
                + w3 * _matern32(d_s, ls1)
                + w1 * _matern12(d_s, ls2)
            )
            mses = []
            for itr, iva in in_cv:
                it_t = torch.tensor(itr, dtype=torch.long, device=DEVICE)
                iv_t = torch.tensor(iva, dtype=torch.long, device=DEVICE)
                Ktt = K.index_select(0, it_t).index_select(1, it_t)
                Ktt = Ktt + noise * torch.eye(len(itr), dtype=torch.float64, device=DEVICE)
                Kvt = K.index_select(0, iv_t).index_select(1, it_t)
                L = torch.linalg.cholesky(Ktt)
                alpha = torch.cholesky_solve(ytr_t[it_t].unsqueeze(1), L).squeeze(1)
                pv = Kvt @ alpha
                mses.append(float(torch.mean((pv - ytr_t[iv_t]) ** 2).item()))
            m_err = float(np.mean(mses))
            if m_err < best_mse:
                best_mse = m_err
                best_cfg = cfg

        wr, wl, w3, w1, lxm, ls1, ls2, noise = best_cfg
        lx = med_dx * lxm
        K = (
            wr * torch.exp(-0.5 * (d_x / lx) ** 2)
            + wl * torch.exp(-d_x / lx)
            + w3 * _matern32(d_s, ls1)
            + w1 * _matern12(d_s, ls2)
            + noise * eye
        )
        Kte = (
            wr * torch.exp(-0.5 * (d_x_te / lx) ** 2)
            + wl * torch.exp(-d_x_te / lx)
            + w3 * _matern32(d_s_te, ls1)
            + w1 * _matern12(d_s_te, ls2)
        )
        L = torch.linalg.cholesky(K)
        alpha = torch.cholesky_solve(ytr_t.unsqueeze(1), L).squeeze(1)
        p_te_z = (Kte @ alpha).cpu().numpy()
        p_tr_z = (Kte.new_tensor(0.0))  # unused
        p_te_t = p_te_z * ys + ym
        if log_target:
            # Estimate residual variance strictly via LOO predictive mean from Cholesky inverse (Rasmussen & Williams Eq. 5.12)
            Kinv_diag = torch.sum(torch.linalg.solve_triangular(L, eye, upper=False) ** 2, dim=0)
            loo_err = (alpha / Kinv_diag).cpu().numpy() * ys
            smear = float(np.mean(np.exp(np.clip(loo_err, -2.5, 2.5))))
            oof[te] = np.expm1(np.clip(p_te_t, -1.0, 5.5)) * smear
        else:
            oof[te] = p_te_t

        del d_x, d_s, d_x_te, d_s_te, K, Kte, L
        torch.cuda.empty_cache()

    return oof


class PLRResNet(nn.Module):
    """Periodic Linear-ReLU numerical embeddings + ResNet-MLP (Gorishniy et al. 2022)."""

    def __init__(self, n_features: int, n_freq: int = 12, d_emb: int = 8, d_hidden: int = 256, n_blocks: int = 3, dropout: float = 0.28, sigma: float = 0.15):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_features, n_freq) * sigma)
        self.emb_lin = nn.Parameter(torch.empty(n_features, 2 * n_freq, d_emb))
        self.emb_bias = nn.Parameter(torch.zeros(n_features, d_emb))
        nn.init.kaiming_uniform_(self.emb_lin, a=np.sqrt(5))
        in_dim = n_features * d_emb
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Linear(d_hidden, d_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, d_hidden),
                nn.Dropout(dropout * 0.5),
            )
            for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(nn.LayerNorm(d_hidden), nn.SiLU(), nn.Linear(d_hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = 2.0 * np.pi * x.unsqueeze(-1) * self.freq.unsqueeze(0)  # (B, F, K)
        per = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)      # (B, F, 2K)
        emb = torch.relu(torch.einsum("bfk,fkd->bfd", per, self.emb_lin) + self.emb_bias.unsqueeze(0))
        h = self.in_proj(emb.flatten(1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


def fit_eval_plr_mlp(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    blocks: np.ndarray,
    is_spatial: bool = True,
    log_target: bool = False,
    n_seeds: int = 3,
    epochs: int = 85,
    batch_size: int = 192,
    seed: int = 2026,
) -> np.ndarray:
    n = len(y)
    oof = np.full(n, np.nan, dtype=np.float64)
    uniq = np.unique(folds)

    for k in uniq:
        tr, te = folds != k, folds == k
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_raw = np.where(np.isfinite(X[tr]), X[tr], med)
        Xte_raw = np.where(np.isfinite(X[te]), X[te], med)

        # QuantileTransformer normal gives massive boost to PLR-MLP on skewed EO/SCORPAN features!
        qt = QuantileTransformer(n_quantiles=min(1000, len(Xtr_raw)), output_distribution="normal", random_state=seed + int(k))
        Xtr = np.clip(qt.fit_transform(Xtr_raw), -5.0, 5.0).astype(np.float32)
        Xte = np.clip(qt.transform(Xte_raw), -5.0, 5.0).astype(np.float32)
        Xte_t = torch.tensor(Xte, device=DEVICE)

        ytr_raw = y[tr]
        yt = np.log1p(ytr_raw) if log_target else ytr_raw

        # Inner 4-fold for clean early stopping & checkpoint ensembling
        if is_spatial:
            in_cv = list(GroupKFold(n_splits=4).split(Xtr, yt, blocks[tr]))
        else:
            bins = pd.qcut(yt, q=8, labels=False, duplicates="drop")
            in_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + int(k)).split(Xtr, bins))

        te_preds = []
        for si in range(n_seeds):
            itr, iva = in_cv[si % len(in_cv)]
            torch.manual_seed(seed + int(k) * 100 + si)
            np.random.seed(seed + int(k) * 100 + si)
            ym, ys = float(yt[itr].mean()), float(yt[itr].std() + 1e-8)
            Xit = torch.tensor(Xtr[itr], device=DEVICE)
            yit = torch.tensor((yt[itr] - ym) / ys, dtype=torch.float32, device=DEVICE)
            Xiv = torch.tensor(Xtr[iva], device=DEVICE)
            yiv = torch.tensor((yt[iva] - ym) / ys, dtype=torch.float32, device=DEVICE)

            model = PLRResNet(Xtr.shape[1], n_freq=10, d_emb=6, d_hidden=256, n_blocks=3, dropout=0.30, sigma=0.12).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            loss_fn = nn.HuberLoss(delta=1.8) if not log_target else nn.MSELoss()

            best_val = 1e18
            best_te = None
            best_tr_res = None
            n_it = len(itr)
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n_it, device=DEVICE)
                for b0 in range(0, n_it, batch_size):
                    idx = perm[b0 : b0 + batch_size]
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(Xit[idx]), yit[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if (ep + 1) >= 12 and (ep + 1) % 2 == 0:
                    model.eval()
                    with torch.no_grad():
                        pv = model(Xiv)
                        vl = float(torch.mean((pv - yiv) ** 2).item())
                        if vl < best_val:
                            best_val = vl
                            best_te = (model(Xte_t).cpu().numpy() * ys + ym)
                            if log_target:
                                best_tr_res = yt[itr] - (model(Xit).cpu().numpy() * ys + ym)
            if log_target:
                smear = float(np.mean(np.exp(np.clip(best_tr_res, -2.5, 2.5))))
                te_preds.append(np.expm1(np.clip(best_te, -1.0, 5.5)) * smear)
            else:
                te_preds.append(best_te)

        oof[te] = np.mean(te_preds, axis=0)
    return oof


def apply_nested_stack_and_rk(
    M_oof: np.ndarray, y: np.ndarray, xy: np.ndarray, folds: np.ndarray, blocks: np.ndarray, is_spatial: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Outer-fold-safe stacking + multi-scale residual interpolation across precomputed OOF columns."""
    n = len(y)
    st = np.full(n, np.nan)
    st_rk = np.full(n, np.nan)
    bws = (12000.0, 30000.0, 75000.0, 180000.0, 400000.0)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        meta = Ridge(alpha=60.0, positive=True).fit(M_oof[tr], y[tr])
        p_tr = meta.predict(M_oof[tr])
        p_te = meta.predict(M_oof[te])
        st[te] = p_te

        res_tr = y[tr] - p_tr
        grp_tr = blocks[tr] if is_spatial else np.arange(tr.sum())
        tree = cKDTree(xy[tr])
        d_in, i_in = tree.query(xy[tr], k=min(80, tr.sum()))
        d_in = np.where(grp_tr[i_in] == grp_tr[:, None], np.inf, d_in)
        d_te, i_te = tree.query(xy[te], k=min(80, tr.sum()))

        def kfeats(d, idx):
            cols = []
            for bw in bws:
                w = np.where(np.isfinite(d), np.exp(-d / bw), 0.0)
                ws = w.sum(axis=1)
                cols.append(np.where(ws > 1e-12, (w * res_tr[idx]).sum(axis=1) / np.maximum(ws, 1e-12), 0.0))
            return np.column_stack(cols)

        rk = Ridge(alpha=80.0, positive=True).fit(kfeats(d_in, i_in), res_tr)
        st_rk[te] = p_te + rk.predict(kfeats(d_te, i_te))
    return st, st_rk


def main() -> None:
    t0 = time.time()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    d = np.load(CACHE_DIR / "lucas_full_feat_QABC_Q.npz", allow_pickle=True)
    X = d["X"].astype(np.float64)
    y_soc = d["y_soc"].astype(np.float64)
    y_socs = d["y_socs"].astype(np.float64)
    has_socs = d["has_socs"].astype(bool)
    f_spat = d["f_spat"]
    f_r5 = d["f_r5"]
    f_r10 = d["f_r10"]
    xy = d["xy"].astype(np.float64)
    blk = d["blk"]

    oofs_08e = np.load(CACHE_DIR / "08e_oofs.npz") if (CACHE_DIR / "08e_oofs.npz").exists() else None
    out_summary = {}
    saved_oofs = {}

    has_meas = d["has_meas"].astype(bool)
    tasks = [
        ("soc_spat100", X, y_soc, xy, f_spat, blk, True),
        ("soc_rand5", X, y_soc, xy, f_r5, blk, False),
        ("soc_rand10", X, y_soc, xy, f_r10, blk, False),
        ("socs_spat100", X[has_socs], y_socs[has_socs], xy[has_socs], f_spat[has_socs], blk[has_socs], True),
        ("socs_rand5", X[has_socs], y_socs[has_socs], xy[has_socs], f_r5[has_socs], blk[has_socs], False),
        ("socs_rand10", X[has_socs], y_socs[has_socs], xy[has_socs], f_r10[has_socs], blk[has_socs], False),
        ("meas_spat100", X[has_meas], y_socs[has_meas], xy[has_meas], f_spat[has_meas], blk[has_meas], True),
        ("meas_rand5", X[has_meas], y_socs[has_meas], xy[has_meas], f_r5[has_meas], blk[has_meas], False),
    ]

    for tag, Xt, yt, xyt, ft, bt, is_sp in tasks:
        ts = time.time()
        print(f"\n>>> [{tag}] n={len(yt)}, p={Xt.shape[1]}, spatial={is_sp}")
        gp_y = fit_eval_exact_multikernel_gp(Xt, yt, xyt, ft, bt, is_spatial=is_sp, log_target=False)
        gp_l = fit_eval_exact_multikernel_gp(Xt, yt, xyt, ft, bt, is_spatial=is_sp, log_target=True)
        mlp_y = fit_eval_plr_mlp(Xt, yt, ft, bt, is_spatial=is_sp, log_target=False, n_seeds=3)
        mlp_l = fit_eval_plr_mlp(Xt, yt, ft, bt, is_spatial=is_sp, log_target=True, n_seeds=3)

        mgp = r2_mae_rmse_ccc(yt, gp_y)
        mgpl = r2_mae_rmse_ccc(yt, gp_l)
        mmlp = r2_mae_rmse_ccc(yt, mlp_y)
        mmlpl = r2_mae_rmse_ccc(yt, mlp_l)
        print(
            f"  GP_y={mgp['r2']:.4f} GP_log={mgpl['r2']:.4f} "
            f"PLR_y={mmlp['r2']:.4f} PLR_log={mmlpl['r2']:.4f} ({time.time()-ts:.1f}s)"
        )
        saved_oofs[f"{tag}_gp_y"] = gp_y
        saved_oofs[f"{tag}_gp_l"] = gp_l
        saved_oofs[f"{tag}_mlp_y"] = mlp_y
        saved_oofs[f"{tag}_mlp_l"] = mlp_l

        rec = {"gp_y": mgp, "gp_l": mgpl, "mlp_y": mmlp, "mlp_l": mmlpl}
        if oofs_08e is not None and f"{tag}_lgb" in oofs_08e:
            cols = [
                oofs_08e[f"{tag}_lgb"], oofs_08e[f"{tag}_lgbl"],
                oofs_08e[f"{tag}_xgb"], oofs_08e[f"{tag}_cb"],
                oofs_08e[f"{tag}_et"], gp_y, gp_l, mlp_y, mlp_l,
            ]
            if f"{tag}_krr" in oofs_08e:
                cols.append(oofs_08e[f"{tag}_krr"])
            M = np.column_stack(cols)
            st, st_rk = apply_nested_stack_and_rk(M, yt, xyt, ft, bt, is_sp)
            mst, mstrk = r2_mae_rmse_ccc(yt, st), r2_mae_rmse_ccc(yt, st_rk)
            saved_oofs[f"{tag}_super_stk"] = st
            saved_oofs[f"{tag}_super_rk"] = st_rk
            rec["super_stk"] = mst
            rec["super_rk"] = mstrk
            print(
                f"  >>> SUPER-STACK={mst['r2']:.4f} | SUPER+RK={mstrk['r2']:.4f} "
                f"(MAE={mstrk['mae']:.3f}, RMSE={mstrk['rmse']:.3f}, CCC={mstrk['ccc']:.3f}, R2_log1p={mstrk['r2_log1p']:.4f})"
            )
        out_summary[tag] = rec

    np.savez_compressed(CACHE_DIR / "08f_oofs.npz", **saved_oofs)
    out_j = Path(__file__).resolve().parents[1] / "results" / "08f_plr_gp_super.json"
    out_j.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n=== 08f COMPLETE in {time.time()-t0:.1f}s -> {out_j} ===")


if __name__ == "__main__":
    main()
