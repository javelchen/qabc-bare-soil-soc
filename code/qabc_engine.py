#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qabc_engine.py (v2 - Stage 2 physics & key-mapped weights fix)
Fold-safe, fully vectorized engine for:
  1. Fitting bare-soil index quantile normalization (1st-99th pct) strictly inside training folds
     with physically consistent McFeeters NDWI water-guard (NDWI >= -0.05 -> score 0; non-water higher = barer)
  2. Fitting objective index weight schemes (Literature key-mapped from config.yaml, Equal, CRITIC, Entropy, PCA-PC1)
     strictly inside training folds
  3. Computing continuous Quality-Aware Bare-Soil Composites QABC(tau), Barest Pixel (BP),
     and pixel-level quality metadata Q (n_obs, S_max, S_mean, H_w, min_NDVI, min_NBR2, max_BSI)

Zero test-sample leakage and zero target-label usage in unsupervised normalization & weighting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

INDEX_NAMES = ["NDVI", "BSI", "DBSI", "NBR2", "EVI", "SAVI", "NDWI", "BI"]
BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
NDWI_COL_IDX = INDEX_NAMES.index("NDWI")


def _load_index_config() -> tuple[np.ndarray, np.ndarray, float]:
    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    idx_cfg = cfg["indices"]
    signs = np.array([float(idx_cfg["bare_direction"][nm]) for nm in INDEX_NAMES], dtype=np.float64)
    lit_w = np.array([float(idx_cfg["literature_weights"][nm]) for nm in INDEX_NAMES], dtype=np.float64)
    lit_w = lit_w / np.sum(lit_w)
    water_guard = float(idx_cfg.get("ndwi_water_guard", -0.05))
    return signs, lit_w, water_guard


BARE_SIGN, LIT_WEIGHTS, NDWI_WATER_GUARD = _load_index_config()


class DailyPacked:
    """Compact contiguous numpy view of daily observations grouped by sample_id for fast vectorized ops."""

    def __init__(self, daily_df: pd.DataFrame):
        df = daily_df.sort_values(["sample_id", "utc_date"]).reset_index(drop=True)
        codes, uniques = pd.factorize(df["sample_id"], sort=False)
        self.sample_ids = np.asarray(uniques)
        self.sid_to_idx = {sid: i for i, sid in enumerate(self.sample_ids)}
        self.n_samples = len(self.sample_ids)
        self.sample_code = codes.astype(np.int32)
        self.bands = df[BAND_NAMES].to_numpy(dtype=np.float64)
        self.indices = df[INDEX_NAMES].to_numpy(dtype=np.float64)
        self.is_water = self.indices[:, NDWI_COL_IDX] >= NDWI_WATER_GUARD
        self.n_obs_per_sample = np.bincount(self.sample_code, minlength=self.n_samples).astype(np.float64)

        # Precompute per-sample static min/max physical extrema (purely per-pixel, fold-independent)
        n = self.n_samples
        self.min_ndvi = np.full(n, np.inf)
        self.min_nbr2 = np.full(n, np.inf)
        self.max_bsi = np.full(n, -np.inf)
        np.minimum.at(self.min_ndvi, self.sample_code, self.indices[:, 0])
        np.minimum.at(self.min_nbr2, self.sample_code, self.indices[:, 3])
        np.maximum.at(self.max_bsi, self.sample_code, self.indices[:, 1])

    def row_mask_for_sids(self, sids: set[str] | np.ndarray) -> np.ndarray:
        idx_set = np.array([self.sid_to_idx[s] for s in sids if s in self.sid_to_idx], dtype=np.int32)
        lut = np.zeros(self.n_samples, dtype=bool)
        lut[idx_set] = True
        return lut[self.sample_code]


def fit_normalizer(
    packed: DailyPacked,
    train_sids: set[str] | np.ndarray,
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 1st-99th percentile bounds on oriented non-water indices strictly inside training samples."""
    rmask = packed.row_mask_for_sids(train_sids) & (~packed.is_water)
    if rmask.sum() < 10:
        rmask = packed.row_mask_for_sids(train_sids)
    oriented = packed.indices[rmask] * BARE_SIGN[None, :]
    lo = np.quantile(oriented, q_low, axis=0)
    hi = np.quantile(oriented, q_high, axis=0)
    span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
    return lo, span


def transform_indices_01(packed: DailyPacked, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Transform all daily index rows to [0, 1] (higher = barer), enforcing NDWI water guard."""
    oriented = packed.indices * BARE_SIGN[None, :]
    z = (oriented - lo[None, :]) / span[None, :]
    z = np.clip(z, 0.0, 1.0)
    # Standing water pixels (McFeeters NDWI >= -0.05) get zero bare-soil score across NDWI (and suppressed overall)
    if np.any(packed.is_water):
        z[packed.is_water, NDWI_COL_IDX] = 0.0
    return z


def fit_weights(
    z_train: np.ndarray,
    method: str = "literature",
    custom_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute non-negative weights summing to 1 strictly from training normalized indices z_train."""
    if custom_weights is not None:
        w = np.asarray(custom_weights, dtype=np.float64).ravel()
        assert w.size == len(INDEX_NAMES)
        w = np.clip(w, 0.0, None)
        return w / np.sum(w)

    if method == "literature":
        return LIT_WEIGHTS.copy()
    if method == "equal":
        return np.full(len(INDEX_NAMES), 1.0 / len(INDEX_NAMES), dtype=np.float64)

    if method == "critic":
        # Diakoulaki et al. (1995): C_j = sigma_j * sum_k (1 - r_jk)
        sigma = np.std(z_train, axis=0, ddof=1)
        corr = np.corrcoef(z_train, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        conflict = np.sum(1.0 - corr, axis=1)
        c_score = np.clip(sigma * conflict, 0.0, None)
        return c_score / np.sum(c_score)

    if method == "entropy":
        eps = 1e-12
        col_sum = np.sum(z_train, axis=0) + eps
        p = z_train / col_sum[None, :]
        n = z_train.shape[0]
        k = 1.0 / np.log(n)
        e_j = -k * np.sum(np.where(p > 0, p * np.log(p + eps), 0.0), axis=0)
        d_j = np.clip(1.0 - e_j, 0.0, None)
        if np.sum(d_j) <= 0:
            return np.full(len(INDEX_NAMES), 1.0 / len(INDEX_NAMES), dtype=np.float64)
        return d_j / np.sum(d_j)

    if method == "pca_pc1":
        zc = z_train - np.mean(z_train, axis=0, keepdims=True)
        sd = np.std(zc, axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        zs = zc / sd
        cov = np.cov(zs, rowvar=False)
        _, eigvecs = np.linalg.eigh(cov)
        pc1 = np.abs(eigvecs[:, -1])
        return pc1 / np.sum(pc1)

    raise ValueError(f"Unknown weighting method: {method}")


def compute_qabc_and_bp(
    packed: DailyPacked,
    z_all: np.ndarray,
    weights: np.ndarray,
    tau: float,
    compute_bp: bool = False,
) -> dict[str, np.ndarray]:
    """Vectorized computation of QABC(tau) reflectance, quality metadata Q, and optionally BP."""
    n = packed.n_samples
    codes = packed.sample_code
    scores = z_all @ weights  # (n_rows,) in [0, 1]
    # Hard water-guard suppression on composite score (prevents standing-water dates from dominating soft weights)
    if np.any(packed.is_water):
        scores = np.where(packed.is_water, 0.0, scores)

    s_max = np.full(n, -np.inf, dtype=np.float64)
    np.maximum.at(s_max, codes, scores)
    s_sum = np.bincount(codes, weights=scores, minlength=n)
    s_mean = s_sum / np.maximum(packed.n_obs_per_sample, 1.0)

    logits = (scores - s_max[codes]) / float(tau)
    exp_l = np.exp(np.clip(logits, -500.0, 0.0))
    denom = np.bincount(codes, weights=exp_l, minlength=n)
    w_row = exp_l / denom[codes]

    comp_bands = np.zeros((n, len(BAND_NAMES)), dtype=np.float64)
    for j in range(len(BAND_NAMES)):
        comp_bands[:, j] = np.bincount(codes, weights=w_row * packed.bands[:, j], minlength=n)

    w_log_w = np.where(w_row > 1e-15, -w_row * np.log(w_row), 0.0)
    raw_ent = np.bincount(codes, weights=w_log_w, minlength=n)
    log_n = np.where(packed.n_obs_per_sample > 1.0, np.log(packed.n_obs_per_sample), 1.0)
    norm_ent = np.where(packed.n_obs_per_sample > 1.0, raw_ent / log_n, 0.0)

    q_meta = np.column_stack([
        packed.n_obs_per_sample,
        s_max,
        s_mean,
        norm_ent,
        packed.min_ndvi,
        packed.min_nbr2,
        packed.max_bsi,
    ])

    out = {
        "bands": comp_bands,
        "q_meta": q_meta,
        "q_names": ["q_n_obs", "q_S_max", "q_S_mean", "q_H_w", "q_min_NDVI", "q_min_NBR2", "q_max_BSI"],
    }

    if compute_bp:
        is_max = scores >= (s_max[codes] - 1e-12)
        bp_bands = np.zeros((n, len(BAND_NAMES)), dtype=np.float64)
        tie_cnt = np.bincount(codes, weights=is_max.astype(np.float64), minlength=n)
        for j in range(len(BAND_NAMES)):
            bp_bands[:, j] = np.bincount(codes, weights=is_max * packed.bands[:, j], minlength=n) / np.maximum(tie_cnt, 1.0)
        out["bp_bands"] = bp_bands

    return out


def derive_spectral_indices_from_bands(bands_mat: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Compute the 8 bare-soil indices from a (n_samples, 10) composite band matrix."""
    eps = 1e-8
    b2, b3, b4, b8, b11, b12 = (
        bands_mat[:, 0], bands_mat[:, 1], bands_mat[:, 2],
        bands_mat[:, 6], bands_mat[:, 8], bands_mat[:, 9],
    )
    ndvi = (b8 - b4) / (b8 + b4 + eps)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + eps)
    dbsi = (b11 - b3) / (b11 + b3 + eps) - ndvi
    nbr2 = (b11 - b12) / (b11 + b12 + eps)
    evi_den = b8 + 6.0 * b4 - 7.5 * b2 + 1.0
    evi = np.clip(np.where(np.abs(evi_den) > 1e-4, 2.5 * (b8 - b4) / evi_den, 0.0), -2.0, 2.0)
    savi = ((b8 - b4) / (b8 + b4 + 0.5)) * 1.5
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    bi = np.sqrt((b4 ** 2 + b3 ** 2 + b2 ** 2) / 3.0)
    mat = np.column_stack([ndvi, bsi, dbsi, nbr2, evi, savi, ndwi, bi])
    names = [f"comp_{x}" for x in INDEX_NAMES]
    return mat, names
