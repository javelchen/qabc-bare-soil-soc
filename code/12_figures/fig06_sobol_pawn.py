#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig06_sobol_pawn.py
Ultra-clean Sobol/PAWN sensitivity chart:
  - Moved floating MAE SD / rho / PC1 summary stats cleanly into Fig. 6 caption
  - Tightened gap between panels (a) and (b) (wspace=0.042, zero wasted whitespace!)
  - Substantially enlarged crisp bold TNR typography (600 DPI).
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


def draw_liao_matrix_legend(ax: plt.Axes) -> None:
    bx, by = 0.678, 0.062
    bw, bh = 0.132, 0.098
    gap_x, gap_y = 0.026, 0.028

    ax.text(bx + bw * 0.5, by + 2 * bh + gap_y + 0.022, "PAWN\n(KS)", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=11.0, fontweight="bold",
            color="#111827", linespacing=1.02, zorder=10)
    ax.text(bx + bw + gap_x + bw * 0.5, by + 2 * bh + gap_y + 0.022, "Sobol\n" + r"($S_T$)", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=11.0, fontweight="bold",
            color="#111827", linespacing=1.02, zorder=10)

    ax.text(bx - 0.018, by + bh + gap_y + bh * 0.5, "VIF < 5", transform=ax.transAxes,
            ha="right", va="center", fontsize=11.0, fontweight="bold", color="#8C1D40", zorder=10)
    ax.text(bx - 0.018, by + bh * 0.5, "Collinear", transform=ax.transAxes,
            ha="right", va="center", fontsize=11.0, fontweight="bold", color="#8C5319", zorder=10)

    swatches = [
        (bx,              by + bh + gap_y, "#E49CA8"),
        (bx + bw + gap_x, by + bh + gap_y, "#A82846"),
        (bx,              by,              "#F5D08A"),
        (bx + bw + gap_x, by,              "#D9822B"),
    ]
    for sx, sy, col in swatches:
        ax.add_patch(mpatches.Rectangle((sx, sy), bw, bh, transform=ax.transAxes,
                                        facecolor=col, edgecolor="#1F2937", lw=0.75, zorder=10))


def main() -> None:
    sl.apply_rse_style(base_size=12.0)
    gjson = json.loads((sl.RESULTS_DIR / "07_weight_sensitivity_full.json").read_text(encoding="utf-8"))

    vifs = gjson["index_collinearity_and_pca"]["vif"]
    gsa_soc = gjson["global_sensitivity"]["soc_conc"]
    gsa_socs = gjson["global_sensitivity"]["socs_all"]

    names = list(gsa_soc["sobol"].keys())
    orth_nm = sorted([nm for nm in names if vifs[nm] < 5.0],
                     key=lambda nm: 0.5 * (gsa_soc["sobol"][nm]["ST"] + gsa_socs["sobol"][nm]["ST"]), reverse=True)
    coll_nm = sorted([nm for nm in names if vifs[nm] >= 5.0],
                     key=lambda nm: 0.5 * (gsa_soc["sobol"][nm]["ST"] + gsa_socs["sobol"][nm]["ST"]), reverse=True)
    names = orth_nm + coll_nm
    names_h = names[::-1]
    y = np.arange(len(names_h))
    h = 0.37

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.60, 5.25), sharey=True)
    fig.subplots_adjust(wspace=0.042, left=0.110, right=0.988, top=0.905, bottom=0.160)

    for ax, gsa, letter in [
        (ax_a, gsa_soc, "a"),
        (ax_b, gsa_socs, "b"),
    ]:
        st = np.array([gsa["sobol"][nm]["ST"] for nm in names_h])
        st_c = np.array([gsa["sobol"][nm]["ST_conf"] for nm in names_h])
        pw = np.array([gsa["pawn"][nm]["median"] for nm in names_h])

        for yi, nm, v_st, v_sc, v_pw in zip(y, names_h, st, st_c, pw):
            is_orth = vifs[nm] < 5.0
            c_top = "#E49CA8" if is_orth else "#F5D08A"
            c_bot = "#A82846" if is_orth else "#D9822B"

            ax.barh(yi + h / 2, v_pw, height=h, color=c_top, edgecolor="#1F2937", lw=0.55, zorder=3)
            ax.barh(yi - h / 2, v_st, height=h, color=c_bot, edgecolor="#1F2937", lw=0.55, zorder=3)
            ax.errorbar(v_st, yi - h / 2, xerr=v_sc, fmt="none", ecolor="#1F2937",
                        elinewidth=1.15, capsize=2.8, capthick=1.05, zorder=4)

            tip = max(v_pw, v_st + v_sc)
            vtxt = f"VIF {vifs[nm]:.2f}" if vifs[nm] < 10 else f"VIF {vifs[nm]:.0f}"
            ax.text(tip + 0.025, yi, vtxt, ha="left", va="center", fontsize=11.0,
                    fontweight="bold", color="#8C1D40" if is_orth else "#374151", zorder=6)

        ax.axhline(len(names_h) - 2.5, color="#94A3B8", lw=1.05, ls="-", zorder=1)
        if letter == "b":
            draw_liao_matrix_legend(ax)

        ax.set_xlim(0.0, 1.24)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_ylim(-0.62, len(names_h) - 0.35)
        ax.set_xlabel("Global sensitivity index", fontsize=13.6, fontweight="bold", labelpad=5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111827"); sp.set_linewidth(1.15)
        ax.tick_params(direction="out", length=3.8, width=1.0, labelsize=11.8)
        sl.add_panel_label(ax, letter, x=-0.01, y=1.022, fontsize=16.2)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(names_h, fontsize=12.4)
    for tl, nm in zip(ax_a.get_yticklabels(), names_h):
        if vifs[nm] < 5.0:
            tl.set_fontweight("bold")
            tl.set_color("#8C1D40")

    sl.save_fig(fig, "Fig06_sobol_pawn_sensitivity", dpi=600)


if __name__ == "__main__":
    main()
