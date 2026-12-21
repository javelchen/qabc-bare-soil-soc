#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig05_scatter_matrix.py
Fig. 5: Ultra-clean 2 rows x 3 cols 1:1 density scatter matrix:
  - Deleted redundant bottom '1:1 / OLS fitted line' legend (explained clearly in caption!)
  - Moved 'Sparse – Dense' colorbar to the RIGHT side vertically, spanning EXACTLY from the
    bottom spine of Row 2 to the top spine of Row 1!
  - Tightened column & row spacing (zero excess whitespace), enlarged bold TNR typography (600 DPI).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics_lib
import style_lib as sl


def fast_density(x: np.ndarray, y: np.ndarray, bins: int = 85) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    h, xe, ye = np.histogram2d(x, y, bins=bins)
    h = gaussian_filter(h, sigma=1.4)
    ix = np.clip(np.digitize(x, xe) - 1, 0, bins - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, bins - 1)
    return np.sqrt(h[ix, iy])


def main() -> None:
    sl.apply_tnr_style(base_size=12.6)

    cmap_tmpl = mpl.colors.LinearSegmentedColormap.from_list(
        "template_density",
        ["#3B4C9B", "#2E7E9B", "#3BA58B", "#88C76A", "#F2CE54"],
        N=256,
    )

    df_soc_b = pd.read_parquet(sl.DERIVED_DIR / "oof_cohortB_soc_conc_SpecEnv_SpecEnv.parquet")
    df_socs_b = pd.read_parquet(sl.DERIVED_DIR / "oof_cohortB_socs_all_SpecEnv_SpecEnv.parquet")
    df_soc_m = pd.read_parquet(sl.DERIVED_DIR / "oof_models_soc_conc.parquet")
    df_socs_m = pd.read_parquet(sl.DERIVED_DIR / "oof_models_socs_all.parquet")

    col_specs = [
        (df_soc_b, "pred_HF_primary", df_socs_b, "pred_HF_primary"),
        (df_soc_m, "pred_QABC-SuperStack", df_socs_m, "pred_QABC-SuperStack"),
        (df_soc_m, "pred_rand10_QABC-SuperStack", df_socs_m, "pred_rand10_QABC-SuperStack"),
    ]
    row_meta = [
        ("soc_g_kg", (0, 52), 10, r"Observed SOC (g kg$^{-1}$)", r"Predicted SOC (g kg$^{-1}$)"),
        ("socs_mg_ha", (0, 108), 20, r"Observed SOC stock (Mg C ha$^{-1}$)", r"Predicted SOC stock (Mg C ha$^{-1}$)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.60, 7.60))
    fig.subplots_adjust(wspace=0.10, hspace=0.31, left=0.088, right=0.908, top=0.942, bottom=0.095)

    letters = ["a", "b", "c", "d", "e", "f"]
    li = 0
    for r_idx, (ycol, lim, step, xlab, ylab) in enumerate(row_meta):
        for c_idx, (ds0, pc0, ds1, pc1) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            df = ds0 if r_idx == 0 else ds1
            pcol = pc0 if r_idx == 0 else pc1

            y = df[ycol].to_numpy(dtype=np.float64)
            yp = df[pcol].to_numpy(dtype=np.float64)
            met = metrics_lib.regression_metrics(y, yp)

            z = fast_density(y, yp, bins=85)
            order = np.argsort(z)
            ax.scatter(
                y[order], yp[order], c=z[order], cmap=cmap_tmpl,
                s=6.0, alpha=0.82, edgecolors="none", rasterized=True, zorder=2,
            )

            ax.plot([lim[0], lim[1]], [lim[0], lim[1]], color="#C62828", lw=1.75, ls="-", zorder=3)
            xs = np.linspace(np.percentile(y, 0.5), np.percentile(y, 99.5), 100)
            ax.plot(xs, met["slope"] * xs + met["intercept"], color="#0F172A", lw=1.75, ls="-", zorder=4)

            ax.set_xlim(lim); ax.set_ylim(lim)
            ax.set_aspect("equal", adjustable="box")
            ticks = np.arange(0, lim[1], step)
            ax.set_xticks(ticks); ax.set_yticks(ticks)
            if c_idx > 0:
                ax.set_yticklabels([])
            ax.tick_params(direction="out", length=3.8, width=1.0, labelsize=12.4)
            for sp in ax.spines.values():
                sp.set_edgecolor("#1F2937"); sp.set_linewidth(1.15)

            stats_txt = (
                f"R² = {met['r2']:.3f}\n"
                f"RMSE = {met['rmse']:.2f}\n"
                f"MAE = {met['mae']:.2f}\n"
                f"CCC = {met['ccc']:.3f}\n"
                f"RPD = {met['rpd']:.2f}"
            )
            ax.text(0.04, 0.96, stats_txt, transform=ax.transAxes, ha="left", va="top",
                    fontsize=11.6, fontweight="bold", color="#0F172A", linespacing=1.18, zorder=10)

            sgn = "+" if met["intercept"] >= 0 else "\u2212"
            eq_txt = f"n = {len(y):,}\ny = {met['slope']:.2f}x {sgn} {abs(met['intercept']):.2f}"
            ax.text(0.96, 0.04, eq_txt, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=11.0, fontweight="bold", color="#0F172A", linespacing=1.18, zorder=10)

            ax.set_xlabel(xlab, fontsize=13.8, fontweight="bold", labelpad=5)
            if c_idx == 0:
                ax.set_ylabel(ylab, fontsize=13.8, fontweight="bold")
            sl.add_panel_label(ax, letters[li], x=0.0, y=1.028, fontsize=16.5)
            li += 1

    # Compute exact rendered bounds of top-right & bottom-right square subplots so vertical colorbar matches 100% height!
    fig.canvas.draw()
    pos_tr = axes[0, 2].get_position()
    pos_br = axes[1, 2].get_position()
    cb_x = pos_tr.x1 + 0.022
    cb_w = 0.022
    cb_y0 = pos_br.y0
    cb_h = pos_tr.y1 - pos_br.y0

    cax = fig.add_axes([cb_x, cb_y0, cb_w, cb_h])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap_tmpl, norm=mpl.colors.Normalize(0, 1), orientation="vertical")
    cb.set_ticks([]); cb.outline.set_linewidth(1.05); cb.outline.set_edgecolor("#1F2937")
    fig.text(cb_x + cb_w * 0.5, pos_tr.y1 + 0.014, "Dense", ha="center", va="bottom",
             fontsize=13.4, fontweight="bold", color="#0F172A")
    fig.text(cb_x + cb_w * 0.5, pos_br.y0 - 0.016, "Sparse", ha="center", va="top",
             fontsize=13.4, fontweight="bold", color="#0F172A")

    sl.save_fig(fig, "Fig05_scatter_1to1_matrix", dpi=600)


if __name__ == "__main__":
    main()
