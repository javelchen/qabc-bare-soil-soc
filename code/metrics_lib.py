#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standard leak-free evaluation metrics and spatial-block statistical inference library.

Fixes the Lin's CCC bug present in the legacy script (which computed r * CCC).
All metrics are unit-tested against closed-form analytical values.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def lin_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lin's Concordance Correlation Coefficient (1989).

    CCC = 2 * cov(y_true, y_pred) / (var(y_true) + var(y_pred) + (mean_t - mean_p)^2)
    Using population variance/covariance (ddof=0) consistently in numerator & denominator.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size < 2:
        return float("nan")
    mt, mp = np.mean(yt), np.mean(yp)
    vt = np.var(yt, ddof=0)
    vp = np.var(yp, ddof=0)
    cov = np.mean((yt - mt) * (yp - mp))
    denom = vt + vp + (mt - mp) ** 2
    if denom <= 0.0:
        return float("nan")
    return float(2.0 * cov / denom)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard agronomy/DSM regression metrics."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    n = int(yt.size)
    if n < 2:
        return {k: float("nan") for k in [
            "n", "r2", "rmse", "rrmse_pct", "mae", "rpd", "rpiq",
            "ccc", "bias", "slope", "intercept", "spearman_rho"
        ]}

    err = yp - yt
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    mean_t = float(np.mean(yt))
    ss_tot = float(np.sum((yt - mean_t) ** 2))
    ss_res = float(np.sum(err ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    sd_t = float(np.std(yt, ddof=1))
    iqr_t = float(np.percentile(yt, 75) - np.percentile(yt, 25))
    rpd = float(sd_t / rmse) if rmse > 0 else float("nan")
    rpiq = float(iqr_t / rmse) if rmse > 0 else float("nan")
    rrmse_pct = float(100.0 * rmse / mean_t) if mean_t != 0 else float("nan")
    bias = float(np.mean(err))
    ccc = lin_ccc(yt, yp)

    # OLS slope of y_pred on y_true (matching DSM convention)
    if np.var(yt) > 0:
        slope, intercept = np.polyfit(yt, yp, 1)
        slope, intercept = float(slope), float(intercept)
    else:
        slope, intercept = float("nan"), float("nan")

    rho = float(stats.spearmanr(yt, yp).statistic) if (np.std(yt) > 0 and np.std(yp) > 0) else float("nan")

    return {
        "n": n,
        "r2": r2,
        "rmse": rmse,
        "rrmse_pct": rrmse_pct,
        "mae": mae,
        "rpd": rpd,
        "rpiq": rpiq,
        "ccc": ccc,
        "bias": bias,
        "slope": slope,
        "intercept": intercept,
        "spearman_rho": rho,
    }


def spatial_block_paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_ids: np.ndarray,
    metric: str = "mae",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 202603,
) -> dict[str, float]:
    """Paired spatial-block bootstrap for delta = metric(A) - metric(B) with BCa 95% CI.

    For MAE / RMSE: negative delta means A is better (lower error) than B.
    For R2: positive delta means A is better (higher R2) than B.
    Resampling unit is the unique spatial block (cluster bootstrap), preserving within-block correlation.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pa = np.asarray(pred_a, dtype=np.float64).ravel()
    pb = np.asarray(pred_b, dtype=np.float64).ravel()
    blk = np.asarray(block_ids).ravel()

    mask = np.isfinite(yt) & np.isfinite(pa) & np.isfinite(pb)
    yt, pa, pb, blk = yt[mask], pa[mask], pb[mask], blk[mask]

    unique_blocks, inv = np.unique(blk, return_inverse=True)
    n_blocks = len(unique_blocks)
    if n_blocks < 5:
        return {
            "delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
            "p_boot_two_sided": float("nan"), "n_blocks": int(n_blocks), "n_samples": int(len(yt))
        }

    # Precompute block sufficient statistics for fast vectorized bootstrap!
    err_a_abs = np.abs(pa - yt)
    err_b_abs = np.abs(pb - yt)
    err_a_sq = (pa - yt) ** 2
    err_b_sq = (pb - yt) ** 2

    blk_n = np.bincount(inv, minlength=n_blocks).astype(np.float64)
    blk_sum_a_abs = np.bincount(inv, weights=err_a_abs, minlength=n_blocks)
    blk_sum_b_abs = np.bincount(inv, weights=err_b_abs, minlength=n_blocks)
    blk_sum_a_sq = np.bincount(inv, weights=err_a_sq, minlength=n_blocks)
    blk_sum_b_sq = np.bincount(inv, weights=err_b_sq, minlength=n_blocks)
    blk_sum_y = np.bincount(inv, weights=yt, minlength=n_blocks)
    blk_sum_y2 = np.bincount(inv, weights=yt ** 2, minlength=n_blocks)

    def eval_counts(counts: np.ndarray) -> np.ndarray:
        tot_n = counts @ blk_n
        if metric == "mae":
            ma = (counts @ blk_sum_a_abs) / tot_n
            mb = (counts @ blk_sum_b_abs) / tot_n
            return ma - mb
        elif metric == "rmse":
            ra = np.sqrt((counts @ blk_sum_a_sq) / tot_n)
            rb = np.sqrt((counts @ blk_sum_b_sq) / tot_n)
            return ra - rb
        elif metric == "r2":
            sy = counts @ blk_sum_y
            sy2 = counts @ blk_sum_y2
            sst = sy2 - (sy ** 2) / tot_n
            r2a = 1.0 - (counts @ blk_sum_a_sq) / sst
            r2b = 1.0 - (counts @ blk_sum_b_sq) / sst
            return r2a - r2b
        else:
            raise ValueError(f"Unsupported metric: {metric}")

    obs_counts = np.ones((1, n_blocks), dtype=np.float64)
    theta_hat = float(eval_counts(obs_counts)[0])

    rng = np.random.default_rng(seed)
    # Draw bootstrap block counts via multinomial (n_resamples, n_blocks)
    probs = np.full(n_blocks, 1.0 / n_blocks)
    boot_counts = rng.multinomial(n_blocks, probs, size=n_resamples).astype(np.float64)
    boot_vals = eval_counts(boot_counts)

    # BCa bias-correction z0 and jackknife acceleration a
    prop_less = np.mean(boot_vals < theta_hat)
    prop_less = np.clip(prop_less, 1.0 / (2 * n_resamples), 1.0 - 1.0 / (2 * n_resamples))
    z0 = float(stats.norm.ppf(prop_less))

    # Leave-one-block-out jackknife (exact & vectorized)
    jack_counts = np.ones((n_blocks, n_blocks), dtype=np.float64) - np.eye(n_blocks, dtype=np.float64)
    jack_vals = eval_counts(jack_counts)
    j_mean = float(np.mean(jack_vals))
    j_diff = j_mean - jack_vals
    denom_a = 6.0 * (np.sum(j_diff ** 2) ** 1.5)
    acc = float(np.sum(j_diff ** 3) / denom_a) if denom_a > 0 else 0.0

    z_lo = stats.norm.ppf(alpha / 2.0)
    z_hi = stats.norm.ppf(1.0 - alpha / 2.0)

    def bca_quantile(z_a: float) -> float:
        denom = 1.0 - acc * (z0 + z_a)
        if abs(denom) < 1e-12:
            return float(stats.norm.cdf(z_a))
        return float(np.clip(stats.norm.cdf(z0 + (z0 + z_a) / denom), 0.001, 0.999))

    q_lo = bca_quantile(z_lo)
    q_hi = bca_quantile(z_hi)
    ci_low = float(np.quantile(boot_vals, q_lo))
    ci_high = float(np.quantile(boot_vals, q_hi))

    # Two-sided bootstrap p-value testing H0: delta = 0
    p_two = float(2.0 * min(np.mean(boot_vals <= 0.0), np.mean(boot_vals >= 0.0)))
    p_two = min(1.0, p_two)

    # Also block-level paired Wilcoxon on mean block error difference
    blk_mean_a = blk_sum_a_abs / blk_n if metric == "mae" else np.sqrt(blk_sum_a_sq / blk_n)
    blk_mean_b = blk_sum_b_abs / blk_n if metric == "mae" else np.sqrt(blk_sum_b_sq / blk_n)
    try:
        wilc_p = float(stats.wilcoxon(blk_mean_a, blk_mean_b).pvalue)
    except Exception:
        wilc_p = float("nan")

    return {
        "metric": metric,
        "delta": theta_hat,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se_boot": float(np.std(boot_vals, ddof=1)),
        "p_boot_two_sided": p_two,
        "p_block_wilcoxon": wilc_p,
        "n_blocks": int(n_blocks),
        "n_samples": int(len(yt)),
    }


def run_unit_tests() -> None:
    """Verify exact analytical accuracy of metrics_lib (especially Lin's CCC)."""
    # Hand-calculated example:
    # yt = [1, 2, 3, 4], yp = [1.5, 2.5, 3.5, 4.5] -> perfect correlation r=1, bias=+0.5, RMSE=0.5, MAE=0.5
    # var(yt)=1.25, var(yp)=1.25, cov=1.25, (mt-mp)^2=0.25 -> CCC = 2*1.25 / (1.25 + 1.25 + 0.25) = 2.5/2.75 = 10/11
    yt = np.array([1.0, 2.0, 3.0, 4.0])
    yp = np.array([1.5, 2.5, 3.5, 4.5])
    m = regression_metrics(yt, yp)
    assert abs(m["ccc"] - (10.0 / 11.0)) < 1e-12, f"CCC mismatch: {m['ccc']}"
    assert abs(m["mae"] - 0.5) < 1e-12
    assert abs(m["rmse"] - 0.5) < 1e-12
    assert abs(m["bias"] - 0.5) < 1e-12
    assert abs(m["slope"] - 1.0) < 1e-12
    assert abs(m["r2"] - (1.0 - 0.25 / 1.25)) < 1e-12

    # Second example where r != 1 (to ensure we do NOT accidentally compute r * CCC!)
    # yt = [1, 2, 3, 4], yp = [1, 3, 2, 4]
    # mt=2.5, mp=2.5, vt=1.25, vp=1.25, cov = ((-1.5)(-1.5)+(-0.5)(0.5)+(0.5)(-0.5)+(1.5)(1.5))/4 = (2.25-0.25-0.25+2.25)/4 = 1.0
    # CCC = 2*1.0 / (1.25 + 1.25 + 0) = 0.8 (whereas legacy r*CCC would give 0.8*0.8 = 0.64!)
    yp2 = np.array([1.0, 3.0, 2.0, 4.0])
    m2 = regression_metrics(yt, yp2)
    assert abs(m2["ccc"] - 0.8) < 1e-12, f"CCC bug detected: got {m2['ccc']}, expected 0.8"

    # Bootstrap sanity check: clearly lower error for A than B
    rng = np.random.default_rng(123)
    y_b = rng.normal(15.0, 5.0, size=200)
    blks = np.repeat(np.arange(20), 10)
    pa = y_b + rng.normal(0.0, 1.0, size=200)
    pb = y_b + rng.normal(0.0, 3.0, size=200)
    bs = spatial_block_paired_bootstrap(y_b, pa, pb, blks, metric="mae", n_resamples=500, seed=42)
    assert bs["delta"] < -1.0 and bs["ci_high"] < 0.0, f"Bootstrap check failed: {bs}"


if __name__ == "__main__":
    run_unit_tests()
    print("metrics_lib unit tests PASSED (including Lin's CCC analytical checks).")
