#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS4_baima_stress_test.py
Unified inferno_r-harmonic Baima stress-test chart with substantially enlarged bold TNR fonts
and ZERO dashed lines or rounded boxes (600 DPI).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def main() -> None:
    sl.apply_rse_style(base_size=11.4)
    j11b = json.loads((sl.RESULTS_DIR / "11_baima_supplementary.json").read_text(encoding="utf-8"))

    r_res = j11b["buffered_spatial_cv"]["ridge"]
    l_res = j11b["buffered_spatial_cv"]["lightgbm"]
    m_order = ["C0_Clear", "HF_primary", "HF_ndvi_nbr2", "BP", "QABC", "QABC+Q"][::-1]
    m_lbls = ["C0", "HF", "HF-N", "BP", "QABC", "QABC+Q"][::-1]

    v_r = [float(r_res[m].get("mean_oof_r2", r_res[m]["r2_rep_mean"])) for m in m_order]
    v_l = [float(l_res[m].get("mean_oof_r2", l_res[m]["r2_rep_mean"])) for m in m_order]

    C_RIDGE, C_LGBM = "#6E1E4A", "#E8A648"

    fig, ax = plt.subplots(figsize=(6.90, 4.90))
    fig.subplots_adjust(left=0.205, right=0.970, top=0.955, bottom=0.170)

    y = np.arange(len(m_order)); h = 0.35
    for sep in np.arange(len(m_order) - 1) + 0.5:
        ax.axhline(sep, color="#ECEFF2", lw=0.90, zorder=0)
        ax.plot([-0.008, 0.008], [sep, sep], color="#111827", lw=1.8, zorder=6)

    ax.barh(y + h / 2, v_r, height=h, color=C_RIDGE, edgecolor="#111827", lw=0.80, label="Ridge (linear)", zorder=3)
    ax.barh(y - h / 2, v_l, height=h, color=C_LGBM, edgecolor="#111827", lw=0.80, label="LightGBM (tree)", zorder=3)
    ax.axvline(0.0, color="#111827", lw=1.25, zorder=5)

    for yi, (vr, vl) in enumerate(zip(v_r, v_l)):
        ax.text(vr + 0.012, yi + h / 2, sl.fmt_minus(vr, ".3f"), ha="left", va="center",
                fontsize=10.2, fontweight="bold", color=C_RIDGE)
        if vl >= 0:
            ax.text(vl + 0.012, yi - h / 2, sl.fmt_minus(vl, ".3f"), ha="left", va="center",
                    fontsize=10.0, fontweight="bold", color="#9A5513")
        else:
            ax.text(vl - 0.012, yi - h / 2, sl.fmt_minus(vl, ".3f"), ha="right", va="center",
                    fontsize=10.0, fontweight="bold", color="#9A5513")

    ax.set_yticks(y); ax.set_yticklabels(m_lbls, fontsize=11.4)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color(C_RIDGE)
    ax.set_xlim(-0.205, 0.485)
    ax.set_ylim(-0.52, len(m_order) - 0.48)
    ax.set_xlabel("Buffered spatial CV R² (n = 65)", fontsize=12.4, fontweight="bold", labelpad=5)
    ax.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4])

    for sp in ax.spines.values():
        sp.set_edgecolor("#111827"); sp.set_linewidth(1.10)
    ax.tick_params(axis="x", direction="out", length=3.6, width=0.95, labelsize=10.6)
    ax.tick_params(axis="y", length=0, pad=6)

    ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.968), frameon=False, fontsize=11.0, handlelength=1.8)
    ax.text(0.965, 0.425, "Hard rule H1 retention:\n2 / 65 sites (3.1%)", transform=ax.transAxes,
            ha="right", va="center", fontsize=10.2, color="#B91C1C", fontweight="bold")

    sl.save_fig(fig, "FigS4_baima_stress_test", dpi=600)


if __name__ == "__main__":
    main()
