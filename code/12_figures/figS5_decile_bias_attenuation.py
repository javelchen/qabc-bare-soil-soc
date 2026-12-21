#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS5_decile_bias_attenuation.py
Unified inferno_r-harmonic decile bias plot with substantially enlarged bold TNR fonts
and ZERO dashed lines or rounded boxes (600 DPI).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def smooth_xy(x: np.ndarray, y: np.ndarray, n_pts: int = 240) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    m = np.zeros(n, dtype=np.float64)
    m[0] = (y[1] - y[0]) / (x[1] - x[0])
    m[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    for i in range(1, n - 1):
        m[i] = 0.5 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) + (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
    xs = np.linspace(x[0], x[-1], n_pts)
    ys = np.empty_like(xs)
    for k, xv in enumerate(xs):
        idx = int(np.clip(np.searchsorted(x, xv) - 1, 0, n - 2))
        h = x[idx + 1] - x[idx]
        t = (xv - x[idx]) / h
        t2, t3 = t * t, t * t * t
        ys[k] = (2 * t3 - 3 * t2 + 1) * y[idx] + (t3 - 2 * t2 + t) * h * m[idx] + (-2 * t3 + 3 * t2) * y[idx + 1] + (t3 - t2) * h * m[idx + 1]
    return xs, ys


def main() -> None:
    sl.apply_rse_style(base_size=11.2)
    j17 = json.loads((sl.RESULTS_DIR / "17_revision_supplements.json").read_text(encoding="utf-8"))
    dec = j17["decile_attenuation"]

    C_SP_LINE, C_SP_FILL = "#5B1A5C", "#9E5C9E"
    C_R10_LINE, C_R10_FILL = "#D48224", "#F2C06B"

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.50, 4.90))
    fig.subplots_adjust(wspace=0.28, left=0.105, right=0.988, top=0.905, bottom=0.188)

    for ax, tkey, ylabel, letter in [
        (ax_a, "soc_conc", r"Prediction error, Pred. − Obs. (g kg$^{-1}$)", "a"),
        (ax_b, "socs_all", r"Prediction error, Pred. − Obs. (Mg C ha$^{-1}$)", "b"),
    ]:
        sp_rows = dec[tkey]["spat100"]
        r10_rows = dec[tkey]["rand10"]
        d_x = np.arange(1, 11, dtype=float)

        b_sp = np.array([r["bias"] for r in sp_rows], dtype=float)
        sd_sp = np.array([np.sqrt(max(r["rmse"] ** 2 - r["bias"] ** 2, 0.0)) for r in sp_rows], dtype=float)
        b_r10 = np.array([r["bias"] for r in r10_rows], dtype=float)
        sd_r10 = np.array([np.sqrt(max(r["rmse"] ** 2 - r["bias"] ** 2, 0.0)) for r in r10_rows], dtype=float)

        xs, sp_m = smooth_xy(d_x, b_sp)
        _, sp_lo = smooth_xy(d_x, b_sp - sd_sp)
        _, sp_hi = smooth_xy(d_x, b_sp + sd_sp)
        _, r10_m = smooth_xy(d_x, b_r10)
        _, r10_lo = smooth_xy(d_x, b_r10 - sd_r10)
        _, r10_hi = smooth_xy(d_x, b_r10 + sd_r10)

        ax.axhline(0.0, color="#374151", lw=1.05, ls="-", zorder=1)
        ax.fill_between(xs, sp_lo, sp_hi, color=C_SP_FILL, alpha=0.36, edgecolor="none", zorder=2)
        ax.fill_between(xs, r10_lo, r10_hi, color=C_R10_FILL, alpha=0.45, edgecolor="none", zorder=3)
        ax.plot(xs, sp_m, color=C_SP_LINE, lw=2.2, zorder=5)
        ax.plot(xs, r10_m, color=C_R10_LINE, lw=2.1, zorder=6)
        ax.scatter(d_x, b_sp, s=24, color=C_SP_LINE, edgecolor="white", lw=0.6, zorder=7)
        ax.scatter(d_x, b_r10, s=22, color=C_R10_LINE, edgecolor="white", lw=0.6, zorder=7)

        ymin = min(sp_lo.min(), r10_lo.min())
        ymax = max(sp_hi.max(), r10_hi.max())
        yspan = ymax - ymin
        ax.set_ylim(ymin - 0.14 * yspan, ymax + 0.30 * yspan)
        ax.set_xlim(0.72, 10.28)

        ax.annotate(f"D1: {sl.fmt_minus(b_sp[0], '+.2f')}", (1, b_sp[0]), xytext=(12, 14), textcoords="offset points",
                    fontsize=9.6, fontweight="bold", color=C_SP_LINE,
                    arrowprops=dict(arrowstyle="-", lw=0.9, color=C_SP_LINE))
        ax.annotate(f"D1: {sl.fmt_minus(b_r10[0], '+.2f')}", (1, b_r10[0]), xytext=(12, -20), textcoords="offset points",
                    fontsize=9.6, fontweight="bold", color=C_R10_LINE,
                    arrowprops=dict(arrowstyle="-", lw=0.9, color=C_R10_LINE))
        ax.annotate(f"D10: {sl.fmt_minus(b_sp[-1], '+.2f')}", (10, b_sp[-1]), xytext=(-86, -18), textcoords="offset points",
                    fontsize=9.6, fontweight="bold", color=C_SP_LINE,
                    arrowprops=dict(arrowstyle="-", lw=0.9, color=C_SP_LINE))
        ax.annotate(f"D10: {sl.fmt_minus(b_r10[-1], '+.2f')}", (10, b_r10[-1]), xytext=(-86, 15), textcoords="offset points",
                    fontsize=9.6, fontweight="bold", color=C_R10_LINE,
                    arrowprops=dict(arrowstyle="-", lw=0.9, color=C_R10_LINE))

        h_leg = [
            mpatches.Patch(facecolor=C_SP_FILL, alpha=0.72, edgecolor=C_SP_LINE, lw=1.0, label="100-km spatial CV (±1 SD)"),
            mpatches.Patch(facecolor=C_R10_FILL, alpha=0.80, edgecolor=C_R10_LINE, lw=1.0, label="10-fold CV (±1 SD)"),
        ]
        ax.legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=1,
                  frameon=False, fontsize=9.8, handlelength=1.2, handletextpad=0.45)

        ax.set_xticks(d_x)
        ax.set_xticklabels([f"D{int(i)}" for i in d_x], fontsize=10.4)
        ax.set_xlabel("Observed decile (D1 = lowest, D10 = highest)", fontsize=11.8, fontweight="bold", labelpad=5)
        ax.set_ylabel(ylabel, fontsize=11.8, fontweight="bold")
        for sp in ax.spines.values():
            sp.set_edgecolor("#111827"); sp.set_linewidth(1.05)
        ax.tick_params(direction="out", length=3.5, width=0.9, labelsize=10.4)
        sl.add_panel_label(ax, letter, x=-0.01, y=1.025, fontsize=14.6)

    sl.save_fig(fig, "FigS5_decile_bias_attenuation", dpi=600)


if __name__ == "__main__":
    main()
