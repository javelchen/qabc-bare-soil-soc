#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS1_pearson_heatmap.py
Substantially enlarged crisp Times New Roman Bold typography across all 38 predictor labels,
top group headers, colorbar, and snug bottom collinearity dot legend (600 DPI).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


GROUPS = [
    ("Optical bands", ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]),
    ("Indices", ["comp_NDVI", "comp_EVI", "comp_SAVI", "comp_BSI", "comp_DBSI", "comp_NDWI", "comp_NBR2", "comp_BI"]),
    ("Quality (Q)", ["q_n_obs", "q_S_max", "q_S_mean", "q_H_w", "q_min_NDVI", "q_min_NBR2", "q_max_BSI"]),
    ("Topo.", ["DSM_m", "DSM_slope_deg"]),
    ("Climate", ["wc_MAT_C", "wc_MDR_C", "wc_isothermality_pct", "wc_bio4_catalog_index",
                 "wc_maxwarm_C", "wc_mincold_C", "wc_temp_range_C", "wc_MAP_mm",
                 "wc_precip_cv", "wc_wetquarter_mm", "wc_dryquarter_mm"]),
]

CLEAN_NM = {
    "B2": "B2 (490 nm)", "B3": "B3 (560 nm)", "B4": "B4 (665 nm)", "B5": "B5 (705 nm)",
    "B6": "B6 (740 nm)", "B7": "B7 (783 nm)", "B8": "B8 (842 nm)", "B8A": "B8A (865 nm)",
    "B11": "B11 (1610 nm)", "B12": "B12 (2190 nm)",
    "comp_NDVI": "NDVI", "comp_EVI": "EVI", "comp_SAVI": "SAVI", "comp_BSI": "BSI",
    "comp_DBSI": "DBSI", "comp_NDWI": "NDWI", "comp_NBR2": "NBR2", "comp_BI": "BI",
    "q_n_obs": r"$N_{\mathrm{obs}}$", "q_S_max": r"$S_{\max}$", "q_S_mean": r"$\bar{S}$",
    "q_H_w": r"$H_w$", "q_min_NDVI": "min NDVI", "q_min_NBR2": "min NBR2", "q_max_BSI": "max BSI",
    "DSM_m": "Elevation", "DSM_slope_deg": "Slope",
    "wc_MAT_C": "BIO1 (MAT)", "wc_MDR_C": "BIO2 (MDR)", "wc_isothermality_pct": "BIO3 (Iso)",
    "wc_bio4_catalog_index": "BIO4 (Tseas)", "wc_maxwarm_C": "BIO5 (Tmax)", "wc_mincold_C": "BIO6 (Tmin)",
    "wc_temp_range_C": "BIO7 (Trng)", "wc_MAP_mm": "BIO12 (MAP)", "wc_precip_cv": "BIO15 (Pseas)",
    "wc_wetquarter_mm": "BIO16 (PwetQ)", "wc_dryquarter_mm": "BIO17 (PdryQ)",
}


def main() -> None:
    sl.apply_rse_style(base_size=11.0)
    df = pd.read_csv(sl.RESULTS_DIR / "09_pearson_corr_soc_conc.csv", index_col=0)

    ordered_cols, grp_spans, pos = [], [], 0
    for gnm, cols in GROUPS:
        present = [c for c in cols if c in df.columns]
        ordered_cols.extend(present)
        grp_spans.append((gnm, pos, pos + len(present)))
        pos += len(present)
    for c in df.columns:
        if c not in ordered_cols:
            ordered_cols.append(c)

    df = df.loc[ordered_cols, ordered_cols]
    mat = df.to_numpy(dtype=np.float64)
    labels = [CLEAN_NM.get(c, c) for c in ordered_cols]
    n = len(labels)

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "meng_corr", ["#214E78", "#6EA3CB", "#D6E6F2", "#F5F5F5", "#F5C8B5", "#D66853", "#8E1B22"], N=256
    )

    fig, ax = plt.subplots(figsize=(11.60, 10.65))
    fig.subplots_adjust(left=0.190, right=0.862, top=0.908, bottom=0.196)
    im = ax.imshow(mat, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal")

    ax.set_xticks(np.arange(n) - 0.5, minor=True)
    ax.set_yticks(np.arange(n) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.75, zorder=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    ii, jj = np.where((np.abs(mat) >= 0.50) & (~np.eye(n, dtype=bool)))
    ax.scatter(jj, ii, s=20.0, color="#111827", edgecolors="none", zorder=4)

    for _, s0, s1 in grp_spans[:-1]:
        ax.axhline(s1 - 0.5, color="#374151", lw=1.15, zorder=5)
        ax.axvline(s1 - 0.5, color="#374151", lw=1.15, zorder=5)

    trans_x = ax.get_xaxis_transform()
    for gnm, s0, s1 in grp_spans:
        x0, x1 = s0 - 0.30, s1 - 0.70
        xm = 0.5 * (x0 + x1)
        ax.plot([x0, x0, x1, x1], [1.012, 1.028, 1.028, 1.012], transform=trans_x,
                color="#1F2937", lw=1.20, clip_on=False, zorder=8)
        ax.text(xm, 1.038, gnm, transform=trans_x, ha="center", va="bottom",
                fontsize=12.4, fontweight="bold", color="#111827", clip_on=False)

    ax.set_xticks(np.arange(n)); ax.set_xticklabels(labels, rotation=48, ha="right", fontsize=10.2)
    ax.set_yticks(np.arange(n)); ax.set_yticklabels(labels, fontsize=10.2)
    ax.tick_params(axis="both", length=3.2, width=0.85, direction="out")
    for sp in ax.spines.values():
        sp.set_edgecolor("#1F2937"); sp.set_linewidth(1.10)

    fig.canvas.draw()
    pos_hm = ax.get_position()
    cax = fig.add_axes([0.880, pos_hm.y0, 0.024, pos_hm.height])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.90); cb.outline.set_edgecolor("#1F2937")
    cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.set_label("Pearson correlation (r)", fontsize=13.0, fontweight="bold", labelpad=7)
    cb.ax.tick_params(labelsize=11.0, direction="out", length=3.4)

    # Snug closely right underneath the rotated x-tick labels (zero wasted vertical gap!)
    dot_h = [mlines.Line2D([], [], color="none", marker="o", ms=7.2, mfc="#111827",
                           label="Strong collinearity (|r| ≥ 0.50; off-diagonal)")]
    fig.legend(handles=dot_h, loc="lower center", bbox_to_anchor=(0.525, 0.068), frameon=False, fontsize=12.2)

    sl.save_fig(fig, "FigS1_pearson_corr_38x38", dpi=600)


if __name__ == "__main__":
    main()
