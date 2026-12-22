#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS3_ablation_and_models.py -> FigS2_ablation_and_models
  - ZERO diagonal hatch stripes (clean unified solid deep-plum vs. warm-amber fills!)
  - ZERO dashed/dotted lines (solid trajectory, solid faint gridlines, solid 0.50 reference!)
  - ZERO obstructive floating box inside panel (b) (moved to caption!)
  - Sharp 90-degree rectangular legend boxes & substantially enlarged bold TNR fonts (600 DPI).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def main() -> None:
    sl.apply_rse_style(base_size=11.0)
    j08q = json.loads((sl.RESULTS_DIR / "08q_ablation_progression.json").read_text(encoding="utf-8"))
    j08 = json.loads((sl.RESULTS_DIR / "08_model_benchmark.json").read_text(encoding="utf-8"))

    C_STOCK = "#5C1E4D"   # Solid deep berry-plum (zero stripes!)
    C_CONC  = "#F0B046"   # Solid warm amber-gold (zero stripes!)

    fig, axes = plt.subplots(1, 2, figsize=(10.20, 5.95), gridspec_kw={"width_ratios": [1.02, 1.22]})
    fig.subplots_adjust(wspace=0.44, left=0.092, right=0.988, top=0.912, bottom=0.185)

    # (a) 7-stage cumulative feature ablation (100% solid fills, zero hatching, zero dashed/dotted lines!)
    ax = axes[0]
    stages = list(j08q["soc_conc"].keys())
    x = np.arange(len(stages))
    ps = [j08q["soc_conc"][s]["p"] for s in stages]
    short_x = [f"S{i+1}\n({p})" for i, p in enumerate(ps)]

    st_sp = np.array([j08q["socs_all"][s]["spat100"]["r2"] for s in stages])
    st_r5 = np.array([j08q["socs_all"][s]["rand5"]["r2"] for s in stages])
    co_sp = np.array([j08q["soc_conc"][s]["spat100"]["r2"] for s in stages])
    co_r5 = np.array([j08q["soc_conc"][s]["rand5"]["r2"] for s in stages])

    bw = 0.36
    for i in range(len(stages)):
        ax.bar(x[i] - 0.19, st_r5[i] - st_sp[i], bottom=st_sp[i], width=bw,
               color=C_STOCK, edgecolor="#111827", lw=0.95, zorder=3)
        ax.bar(x[i] + 0.19, co_r5[i] - co_sp[i], bottom=co_sp[i], width=bw,
               color=C_CONC, edgecolor="#111827", lw=0.95, zorder=3)

    ax.plot(x - 0.19, st_sp, color="#A82846", lw=1.70, ls="-", marker="o", ms=4.8, mfc="white", mec="#A82846", mew=1.2, zorder=5)
    d_co_s5 = co_sp[4] - co_sp[3]
    d_st_s5 = st_sp[4] - st_sp[3]
    ax.annotate(f"Multi-yr EO (100-km)\n+{d_co_s5:.3f} SOC · +{d_st_s5:.3f} Stock",
                xy=(3.73, st_sp[4] + 0.002), xytext=(1.58, 0.492),
                ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#8C1D40",
                arrowprops=dict(arrowstyle="-|>", lw=1.25, color="#8C1D40",
                                connectionstyle="arc3,rad=-0.24"), zorder=7)

    ax.set_xticks(x); ax.set_xticklabels(short_x, fontsize=9.8)
    ax.set_xlim(-0.58, len(stages) - 0.42); ax.set_ylim(0.280, 0.548)
    ax.set_ylabel("Cross-validated R² (LightGBM)", fontsize=12.0, fontweight="bold")
    ax.set_xlabel("Incremental feature stage (p)", fontsize=12.0, fontweight="bold", labelpad=5)
    ax.grid(axis="y", color="#E5E7EB", ls="-", lw=0.65, zorder=0)
    for sp in ax.spines.values():
        sp.set_edgecolor("#111827"); sp.set_linewidth(1.05)
    ax.tick_params(direction="out", length=3.5, width=0.9, labelsize=10.2)

    h_a = [
        mpatches.Patch(facecolor=C_STOCK, edgecolor="#111827", lw=0.9, label="SOC stock (100-km to 5-fold)"),
        mpatches.Patch(facecolor=C_CONC, edgecolor="#111827", lw=0.9, label="SOC conc. (100-km to 5-fold)"),
        mlines.Line2D([], [], color="#A82846", lw=1.70, ls="-", marker="o", ms=4.8, mfc="white", mec="#A82846", label="Stock 100-km trajectory"),
    ]
    ax.legend(handles=h_a, loc="lower right", fontsize=8.8, frameon=True, fancybox=False,
              facecolor="white", edgecolor="#334155")
    sl.add_panel_label(ax, "a", x=-0.01, y=1.024, fontsize=14.6)

    # (b) 13 model families (clean unobstructed top-left — bar-endpoint key in caption!)
    ax = axes[1]
    sp_m = j08["targets"]["socs_all"]["spat100"]["models"]
    r5_m = j08["targets"]["socs_all"]["rand5"]["models"]
    r10_m = j08["targets"]["socs_all"]["rand10"]["models"]
    m_keys = [
        ("PLSR", "PLSR", "#F5DC9C"),
        ("Ridge", "Ridge", "#F5DC9C"),
        ("PLR-ResNet-MLP_log1p", "PLR-MLP (log1p)", "#F4B950"),
        ("RandomForest", "RandomForest", "#EA8D3F"),
        ("ExtraTrees", "ExtraTrees", "#EA8D3F"),
        ("FLAML", "FLAML AutoML", "#DF6B3B"),
        ("CatBoost", "CatBoost", "#DF6B3B"),
        ("LightGBM", "LightGBM", "#DF6B3B"),
        ("XGBoost", "XGBoost", "#DF6B3B"),
        ("QABC-TreeStack", "Tree stack", "#C94C4C"),
        ("QABC-MKGP", "MKGP (11-mod.)", "#9E2A5B"),
        ("GW50_GP", "GW50-GP", "#9E2A5B"),
        ("QABC-SuperStack", "Full stack", "#3B1545"),
    ]
    y_m = np.arange(len(m_keys))
    ax.axvline(0.500, color="#94A3B8", lw=1.05, ls="-", zorder=1)

    for yi, (mk, lbl, col) in enumerate(m_keys):
        v1 = float(sp_m[mk]["r2"]) if mk in sp_m else None
        v5 = float(r5_m[mk]["r2"]) if mk in r5_m else None
        v2 = float(r10_m[mk]["r2"]) if mk in r10_m else None
        is_top = (yi == len(m_keys) - 1)
        if v1 is not None and v2 is not None:
            ax.barh(yi, v2 - v1, left=v1, height=0.60, color=col, edgecolor="#111827", lw=0.95, zorder=3)
            if v5 is not None:
                ax.plot([v5, v5], [yi - 0.28, yi + 0.28], color="white", lw=1.8, zorder=4)
            ax.text(v1 - 0.004, yi, f"{v1:.3f}", ha="right", va="center", fontsize=9.5,
                    fontweight="bold", color="#3B1545" if is_top else "#374151")
            ax.text(v2 + 0.004, yi, f"{v2:.3f}", ha="left", va="center", fontsize=9.5,
                    fontweight="bold", color="#8C1D40" if is_top else "#374151")
        elif v1 is not None:
            ax.scatter([v1], [yi], s=56, color=col, edgecolor="#111827", lw=1.0, zorder=4)
            ax.text(v1 - 0.006, yi, f"{v1:.3f}", ha="right", va="center", fontsize=9.5, fontweight="bold", color="#374151")

    ax.set_yticks(y_m); ax.set_yticklabels([t[1] for t in m_keys], fontsize=10.2)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color("#3B1545")
    ax.set_xlim(0.340, 0.585); ax.set_ylim(-0.65, len(m_keys) - 0.30)
    ax.set_xlabel("Cross-validated R² (SOC stock, n = 6,128)", fontsize=12.0, fontweight="bold", labelpad=5)
    ax.grid(axis="x", color="#E5E7EB", ls="-", lw=0.65, zorder=0)
    for sp in ax.spines.values():
        sp.set_edgecolor("#111827"); sp.set_linewidth(1.05)
    ax.tick_params(direction="out", length=3.5, width=0.9, labelsize=10.2)

    h_b = [
        mpatches.Patch(facecolor="#F5DC9C", edgecolor="#111827", lw=0.9, label="Linear"),
        mpatches.Patch(facecolor="#DF6B3B", edgecolor="#111827", lw=0.9, label="Trees / AutoML"),
        mpatches.Patch(facecolor="#9E2A5B", edgecolor="#111827", lw=0.9, label="Exact GP"),
        mpatches.Patch(facecolor="#3B1545", edgecolor="#111827", lw=0.9, label="Full stack"),
    ]
    ax.legend(handles=h_b, loc="lower right", fontsize=9.2, frameon=True, fancybox=False,
              facecolor="white", edgecolor="#334155")
    sl.add_panel_label(ax, "b", x=-0.01, y=1.024, fontsize=14.6)

    sl.save_fig(fig, "FigS2_ablation_and_models", dpi=600)


if __name__ == "__main__":
    main()
